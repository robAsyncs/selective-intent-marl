"""Fit finite-horizon action values for the send gate from simulator replay.

The send gate is treated as an undiscounted, finite-horizon decision problem
whose decisions are the eligible conflicts in an episode. The state is
``(t, x)``: ``t`` is the number of ticks left (``HORIZON - tick``) and ``x`` is
the ``Features`` tuple from ``send_features``. There are two actions, silent
and send. Q-values are stored as ``values[t][x] = (Q_silent, Q_send)``.

For each branch of a paired replay, the Bellman target is

    y(t) = sum of rewards r_k for k < min(elapsed, t)
           + max_a' Q(t - elapsed, x', a')

where ``x'`` is the next eligible conflict. The bootstrap term is zero when
the episode ended first or when ``t - elapsed <= 1`` (the gate is silent on
the final tick). When ``(t - elapsed, x')`` was never fitted, it is the
baseline ``B(t - elapsed)``, the mean silent-branch target over every probe
fitted at that time. The update averages targets over the transitions pooled
for ``(t, x)``:

    Q(t, x, silent) = mean(y_silent)
    Q(t, x, send)   = mean(y_send) - cost

Every bootstrap reads a smaller ``t``, so one sweep from ``t = 2`` up to
``HORIZON`` is exact backward induction over the pooled data. See the
"Q update" section of README.md.
"""

from collections import defaultdict
from dataclasses import dataclass
from random import Random

from pilot import HORIZON, SendPolicy, competition_distances, run_episode

TRAINING_SEEDS = range(1000, 2000)
PROBES_PER_EPISODE = 20
EXPLORATION_RATES = (0.0, 0.5, 1.0)
DEFAULT_COSTS = (0.0, 0.1, 0.25, 0.5)
TIME_BIN_WIDTH = 25

# (sender's task, sender's steps to the target capped at 4, how many steps
# sooner the sender arrives than the teammate capped at 3). The lead is never
# negative because competition_distances rejects targets the teammate is
# closer to.
#
# With visibility, three flags follow (see visibility_features): whether the
# receiver has the sender in view, whether it can see what the sender holds,
# and whether its watcher prediction already covers the conflict.
Features = tuple[str, int, int] | tuple[str, int, int, bool, bool, bool]


def send_features(controller, state, sender, intent, visibility=False) -> Features | None:
    """Gate D's state at an eligible decision, or None when ineligible.

    Eligibility never depends on ``visibility``, which only appends the
    flags from visibility_features.
    """
    # An eligible message can only redirect a teammate with a conflicting task.
    # Neither that task nor the sender's can deliver a soup on the final tick.
    if intent is None or state.timestep >= HORIZON - 1:
        return None
    distances = competition_distances(controller, state, sender, intent)
    if distances is None:
        return None
    sender_steps, teammate_steps = distances
    features = intent.task, min(sender_steps, 4), min(teammate_steps - sender_steps, 3)
    if visibility:
        features += visibility_features(controller, state, sender, intent)
    return features


def receiver_view(controller, state, sender):
    """(sender in view, sender's held item visible) for the receiver.

    Follows the receiver's observation level (Controller.observe_level and
    view_range). A receiver without observe, or at "blind", sees nothing;
    observe without a level is the original full watcher.
    """
    level = (controller.observe_level or "full") if controller.observe else "blind"
    if level == "blind":
        return False, False
    if level == "view":
        distance = sum(
            abs(a - b)
            for a, b in zip(state.players[sender].position, state.players[1 - sender].position)
        )
        in_view = distance <= controller.view_range
        return in_view, in_view
    if level == "hidden_item":
        # Empty hands are visible; a held item is seen as "something".
        return True, not state.players[sender].has_object()
    return True, True


def prediction_covers(controller, state, sender, intent):
    """Whether the receiver's watcher prediction already does the message's work.

    True when the receiver predicts a task at the sender's target, and every
    task the receiver could choose that conflicts with the sender's intent
    also conflicts with that prediction. The receiver's give-way test then
    gives the same answer with the prediction as with the message, since it
    reads only the conflict and the sender's route to the shared target.
    """
    if not controller.observe:
        return False
    prediction = controller.predict_intent(state, sender)
    if prediction is None or prediction.target != intent.target:
        return False
    receiver = state.players[1 - sender]
    return all(
        task.conflicts_with(prediction)
        for task in controller.candidates(state, receiver)
        if task.conflicts_with(intent)
    )


def visibility_features(controller, state, sender, intent):
    """(in view, item visible, prediction covers) for an eligible decision.

    Each flag uses only what the sender knows: both players' positions, its
    own held item, the kitchen, the receiver's public observation level and
    range, and the public prediction rule, which the sender can run on the
    state the receiver sees.
    """
    in_view, item_visible = receiver_view(controller, state, sender)
    return in_view, item_visible, prediction_covers(controller, state, sender, intent)


@dataclass(frozen=True)
class Outcome:
    """Rewards and state observed up to the next eligible send decision.

    Covers one branch of a paired replay, starting at the probed tick: the
    transition ``(t, x, a) -> (r_0 .. r_{elapsed-1}, t - elapsed, x')``.
    """

    # Ticks from this decision to the next eligible one, or to the episode end.
    elapsed: int
    # Features x' at the next eligible decision, or None if the episode ended.
    successor: Features | None
    # Sparse (offset, reward) pairs. Offset 0 is the reward from the probed
    # tick's own transition.
    rewards: tuple[tuple[int, int], ...]

    def target(self, values, remaining, baseline=None, unseen=None):
        """Return the Bellman target y(t) for this branch with t = remaining.

        ``remaining`` can differ from the time left when the branch was
        recorded, because probes are pooled across a time band. The target is
        re-evaluated as if the decision happened with ``remaining`` ticks left.

        ``baseline[t']`` is the fallback value for a successor with no fitted
        Q at ``t'`` (see fit_send_policy). Without it, an unseen successor
        counts as 0. ``unseen`` is a list that collects one entry per unseen
        bootstrap: True when a baseline covered it, False when it fell back
        to 0.
        """
        # Rewards at offsets >= remaining would fall after the episode ends.
        reward = sum(amount for offset, amount in self.rewards if offset < remaining)
        next_remaining = remaining - self.elapsed
        # No bootstrap after the horizon, or on the final tick, where the gate
        # is always silent and Q is defined as zero.
        if self.successor is None or next_remaining <= 1:
            return reward
        # Greedy (off-policy) bootstrap: max over Q(t', x', silent) and
        # Q(t', x', send). Q(send) already has its message cost subtracted.
        fitted = values[next_remaining].get(self.successor)
        if fitted is not None:
            return reward + max(fitted)
        # Unseen successor. Its true reward-to-go is often 100 or more, so a
        # 0 here would skew one branch of the pair by that much. Use the
        # baseline value at t' instead when one exists.
        fallback = None if baseline is None else baseline[next_remaining]
        if unseen is not None:
            unseen.append(fallback is not None)
        return reward + (0.0 if fallback is None else fallback)


@dataclass(frozen=True)
class Probe:
    """One paired transition: both actions taken from the same state."""

    # Ticks left when the decision was recorded.
    remaining: int
    silence: Outcome
    send: Outcome

    def covers(self, remaining):
        """Whether this probe can supply a target for ``remaining`` ticks left.

        Fitting with no more time than was recorded only drops late rewards.
        Fitting with more time is valid only when both branches reached a next
        decision. Otherwise the recorded episode ended early, and the rewards
        a longer horizon would have seen are missing.
        """
        # A branch cut short by the training horizon supplies no later data.
        return self.remaining >= remaining or (
            self.silence.successor is not None and self.send.successor is not None
        )


@dataclass
class Rollout:
    """One training episode's eligible decisions and per-tick team rewards."""

    # tick -> (features, whether the gate sent). One sender per tick, so a
    # tick holds at most one decision.
    decisions: dict[int, tuple[Features, bool]]
    # rewards[tick] is the team reward from that tick's transition.
    rewards: list[int]

    def outcome(self, tick):
        """Cut the episode at the next eligible decision after ``tick``."""
        for end in range(tick + 1, len(self.rewards)):
            if end in self.decisions:
                successor, _ = self.decisions[end]
                break
        else:
            end, successor = len(self.rewards), None
        rewards = tuple(
            (offset, reward)
            for offset, reward in enumerate(self.rewards[tick:end])
            if reward
        )
        return Outcome(end - tick, successor, rewards)


def rollout(
    controller, seed, rate, override: tuple[int, bool] | None = None, visibility=False
):
    """Run one episode with epsilon-style random sending at eligible conflicts.

    ``rate`` is the send probability at each eligible decision. ``override``
    forces one decision ``(tick, sent)``. Replaying a seed with the opposite
    choice at one tick gives the paired branch. ``visibility`` records the
    longer features; it does not change any decision, since eligibility and
    the random draws do not depend on it.
    """
    rng = Random(f"training-rollout:{seed}")
    trajectory = Rollout({}, [])

    def send(controller, state, sender, intent):
        features = send_features(controller, state, sender, intent, visibility)
        # Draw on every call, eligible or not, so the paired branches use the
        # same random numbers at the same ticks after they diverge.
        draw = rng.random()
        if features is None:
            return False

        tick = state.timestep
        decision = draw < rate
        if override is not None and tick == override[0]:
            decision = override[1]
        trajectory.decisions[tick] = features, decision
        return decision

    run_episode(controller, seed, send, observe_reward=trajectory.rewards.append)
    return trajectory


def time_bin(remaining):
    """Band of TIME_BIN_WIDTH ticks used to pool probes across nearby times."""
    return (remaining - 1) // TIME_BIN_WIDTH


def collect_send_probes(controller, run_rollouts=None, project=None):
    """Replay both actions at the same states using paired simulator seeds.

    Returns probes keyed by ``(time band, features)``. Exploration rates cycle
    across seeds so the data includes histories with no messages, some
    messages and all messages around the probed decision.

    ``run_rollouts(jobs)`` runs ``rollout(controller, seed, rate, override)``
    for each ``(seed, rate, override)`` job and returns the rollouts in job
    order. The default runs them here, one after another. Every rollout is
    seeded, so a parallel ``run_rollouts`` gives the same probes.

    ``project`` maps each recorded feature tuple, at the probe and at its
    successors, to the tuple the probes are keyed by. Rollouts recorded with
    visibility can then also give probes for the shorter features.
    """
    if run_rollouts is None:

        def run_rollouts(jobs):
            return [rollout(controller, *job) for job in jobs]

    seeds = list(TRAINING_SEEDS)
    rates = [EXPLORATION_RATES[index % len(EXPLORATION_RATES)] for index in range(len(seeds))]
    originals = run_rollouts([(seed, rate, None) for seed, rate in zip(seeds, rates)])
    # One stream picks the probed ticks, seed by seed, as decisions come in.
    rng = Random(0)
    picks = [
        (seed, rate, original, tick)
        for seed, rate, original in zip(seeds, rates, originals)
        for tick in rng.sample(
            list(original.decisions), min(PROBES_PER_EPISODE, len(original.decisions))
        )
    ]
    # Same seed and gate stream, opposite action at the probed tick only.
    # Later decisions still follow the exploration rate.
    alternates = run_rollouts(
        [
            (seed, rate, (tick, not original.decisions[tick][1]))
            for seed, rate, original, tick in picks
        ]
    )
    probes = defaultdict(list)
    for (seed, rate, original, tick), alternate in zip(picks, alternates):
        features, sent = original.decisions[tick]
        silence, send = (alternate, original) if sent else (original, alternate)
        silence, send = silence.outcome(tick), send.outcome(tick)
        if project is not None:
            features = project(features)
            silence, send = (
                Outcome(
                    outcome.elapsed,
                    None if outcome.successor is None else project(outcome.successor),
                    outcome.rewards,
                )
                for outcome in (silence, send)
            )
        remaining = HORIZON - tick
        probes[time_bin(remaining), features].append(Probe(remaining, silence, send))
    return probes


def fit_send_policy(probes, cost: float, visibility=False) -> SendPolicy:
    """Fit Q with undiscounted Bellman targets, starting at the end of the episode.

    ``values[t][x]`` holds ``(Q_silent, Q_send)`` for ``t`` ticks left. ``t = 1``
    (the final tick) stays empty because the gate never sends there.
    ``visibility`` must match the features the probes are keyed by.
    """
    values = [{} for _ in range(HORIZON + 1)]
    # baseline[t]: mean silent-branch target over every probe fitted at t,
    # whatever its features. It stands in for Q at an unseen successor.
    baseline = [None] * (HORIZON + 1)
    unseen = []
    # Backward induction: a target at t bootstraps from t - elapsed < t, which
    # was already fitted earlier in this loop, and so was baseline[t - elapsed].
    for remaining in range(2, HORIZON + 1):
        silent_targets = []
        for (band, features), samples in probes.items():
            # Pool probes from the same band, then re-target each one at the
            # exact remaining time.
            if band != time_bin(remaining):
                continue
            usable = [probe for probe in samples if probe.covers(remaining)]
            if usable:
                silence = [
                    probe.silence.target(values, remaining, baseline, unseen)
                    for probe in usable
                ]
                send = [
                    probe.send.target(values, remaining, baseline, unseen)
                    for probe in usable
                ]
                silent_targets.extend(silence)
                # Silence is forced between eligible decisions. Only the send
                # branch pays for the message at the current decision.
                values[remaining][features] = (
                    sum(silence) / len(silence),
                    sum(send) / len(send) - cost,
                )
        if silent_targets:
            baseline[remaining] = sum(silent_targets) / len(silent_targets)

    def send(controller, state, sender, intent):
        features = send_features(controller, state, sender, intent, visibility)
        if features is None:
            return False
        q_silence, q_send = values[HORIZON - state.timestep].get(features, (0.0, 0.0))
        # Greedy action. Ties and unseen states stay silent.
        return q_send > q_silence

    # Fit diagnostics, reported with the results: how many bootstraps read
    # an unseen successor, and how many of those had no baseline either.
    send.fit_stats = {
        "bootstraps_unseen": len(unseen),
        "bootstraps_unseen_without_baseline": unseen.count(False),
    }
    return send

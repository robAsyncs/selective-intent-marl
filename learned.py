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

from collections import defaultdict, deque
from dataclasses import dataclass
from random import Random

import numpy as np

from pilot import EXCLUSIVE_TASKS, HORIZON, SendPolicy, competition_distances, run_episode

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
#
# With recipe, three entries follow those (see recipe_features): the sender
# intent's recipe, whether the conflict is a mixing race, and whether a pot
# holds a mixed soup.
Features = tuple


def send_features(
    controller, state, sender, intent, visibility=False, recipe=False
) -> Features | None:
    """Gate D's state at an eligible decision, or None when ineligible.

    Eligibility never depends on ``visibility`` or ``recipe``, which only
    append the entries from visibility_features and recipe_features, in
    that order.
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
    if recipe:
        features += recipe_features(controller, state, sender, intent)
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


def mixing_conflict(controller, state, sender, intent):
    """Whether the teammate could add a different ingredient to the sender's pot.

    True when some task the teammate could choose conflicts with the
    sender's intent only through its recipe (Intent.conflicts_with), not
    because both tasks are exclusive. Reads the same candidates as
    competition_distances: the teammate's visible held item and the kitchen.
    """
    teammate = state.players[1 - sender]
    return any(
        intent.conflicts_with(task)
        and not (intent.task in EXCLUSIVE_TASKS and task.task in EXCLUSIVE_TASKS)
        for task in controller.candidates(state, teammate)
    )


def mixed_pot(controller, state):
    """Whether any pot holds a soup with more than one kind of ingredient.

    Every order is three of one ingredient, so such a soup is ruined: it
    cooks, occupies the pot and is delivered for nothing. The pots are
    shared kitchen state, visible to both agents.
    """
    return any(
        state.has_object(tile) and len(set(state.get_object(tile).ingredients)) > 1
        for tile in controller.mdp.get_pot_locations()
    )


def recipe_features(controller, state, sender, intent):
    """(recipe, mixing race, mixed pot) for an eligible decision.

    ``recipe`` is the ingredient the sender is adding (Intent.recipe: None,
    "onion" or "tomato"); ``mixing race`` is mixing_conflict; ``mixed pot``
    is mixed_pot. Each uses only what the sender knows: its own intent, the
    teammate's visible held item and the kitchen. The mixed-pot flag marks
    the damage a race leaves behind, so that the bootstrap at the next
    decision can see it.
    """
    return (
        intent.recipe,
        mixing_conflict(controller, state, sender, intent),
        mixed_pot(controller, state),
    )


# Inputs for the linear gate, in this order. Distances are in steps divided
# by 10, so most inputs fall in [0, 1]. The time inputs and a bias are added
# when the gate is fitted or used, because probes are re-timed (see
# linear_row).
# LINEAR_INPUTS are the inputs in an onion-only kitchen without a watching
# receiver, where the original Gate E results were fit. Other kitchens add
# inputs only where they can vary (see linear_input_names), so those results
# are unchanged: the tomato tasks and held item would be always-zero columns
# there that only perturb the ridge solve.
LINEAR_TASKS = tuple(sorted(task for task in EXCLUSIVE_TASKS if "tomato" not in task))
HELD_ITEMS = ("nothing", "onion", "dish", "soup")
LINEAR_INPUTS = (
    *(f"task={task}" for task in LINEAR_TASKS),
    "sender_steps",
    "lead",
    "teammate_distance",
    "path_overlap",
    "path_through_teammate",
    *(f"teammate_holds={item}" for item in HELD_ITEMS),
)
# Two-recipe kitchens: every task and a held tomato, then the recipe inputs
# (the sender's ingredient, and recipe_features' mixing race and mixed pot).
TWO_RECIPE_LINEAR_TASKS = tuple(sorted(EXCLUSIVE_TASKS))
TWO_RECIPE_HELD_ITEMS = (*HELD_ITEMS, "tomato")
RECIPE_INPUTS = ("recipe=onion", "recipe=tomato", "mixing_race", "mixed_pot")
# A watching receiver: visibility_features' three flags.
VISIBILITY_INPUTS = ("in_view", "item_visible", "prediction_covers")
LinearInputs = tuple[float, ...]


def linear_layout(controller):
    """(tasks, held items, recipe inputs?, visibility inputs?) for ``controller``."""
    two_recipe = getattr(controller, "two_recipe", False)
    return (
        TWO_RECIPE_LINEAR_TASKS if two_recipe else LINEAR_TASKS,
        TWO_RECIPE_HELD_ITEMS if two_recipe else HELD_ITEMS,
        two_recipe,
        bool(getattr(controller, "observe", False)),
    )


def linear_input_names(controller):
    """Names of linear_inputs' entries for ``controller``, in order.

    LINEAR_INPUTS in an onion-only kitchen without a watching receiver. A
    two-recipe kitchen uses every task and a held tomato and appends
    RECIPE_INPUTS; a watching receiver appends VISIBILITY_INPUTS.
    """
    tasks, items, recipe, visibility = linear_layout(controller)
    return (
        *(f"task={task}" for task in tasks),
        "sender_steps",
        "lead",
        "teammate_distance",
        "path_overlap",
        "path_through_teammate",
        *(f"teammate_holds={item}" for item in items),
        *(RECIPE_INPUTS if recipe else ()),
        *(VISIBILITY_INPUTS if visibility else ()),
    )


def shortest_path(controller, start, target):
    """Floor tiles on one shortest walk from ``start`` to beside ``target``.

    Breadth-first search over floor tiles, ignoring the other agent. The walk
    ends on a floor tile next to ``target``, where an agent can face it and
    interact. Returns a tuple of tiles excluding ``start``, or None when no
    such tile is reachable. Cached per controller.
    """
    cache = controller.__dict__.setdefault("_linear_paths", {})
    key = start, target
    if key not in cache:
        terrain = controller.mdp.terrain_mtx
        floor = {
            (x, y)
            for y, row in enumerate(terrain)
            for x, tile in enumerate(row)
            if tile == " "
        }
        tx, ty = target
        goals = {(tx + dx, ty + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        previous = {start: None}
        queue = deque([start])
        end = None
        while queue:
            tile = queue.popleft()
            if tile in goals:
                end = tile
                break
            x, y = tile
            for step in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
                if step in floor and step not in previous:
                    previous[step] = tile
                    queue.append(step)
        path = None
        if end is not None:
            path = []
            while end != start:
                path.append(end)
                end = previous[end]
            path = tuple(reversed(path))
        cache[key] = path
    return cache[key]


def linear_inputs(controller, state, sender, intent) -> LinearInputs | None:
    """Inputs for the linear gate at an eligible decision, else None.

    Eligibility is the same as send_features, so both gates act at the same
    conflicts. Beyond the table gate's task, steps and lead, the inputs
    include the proposal's distance to the teammate and projected trajectory
    intersections: how many tiles the sender's and teammate's shortest walks
    to the target share, and whether the sender's walk passes through the
    teammate's tile. The entries follow linear_input_names(controller): the
    task and held-item indicators and the extra flags depend on the kitchen
    and on whether the receiver watches.
    """
    if intent is None or state.timestep >= HORIZON - 1:
        return None
    distances = competition_distances(controller, state, sender, intent)
    if distances is None:
        return None
    sender_steps, teammate_steps = distances
    player, teammate = state.players[sender], state.players[1 - sender]
    mine = shortest_path(controller, player.position, intent.target) or ()
    theirs = shortest_path(controller, teammate.position, intent.target) or ()
    held = teammate.get_object().name if teammate.has_object() else "nothing"
    tasks, items, recipe, visibility = linear_layout(controller)
    extra = ()
    if recipe:
        extra += (
            float(intent.recipe == "onion"),
            float(intent.recipe == "tomato"),
            float(mixing_conflict(controller, state, sender, intent)),
            float(mixed_pot(controller, state)),
        )
    if visibility:
        extra += tuple(map(float, visibility_features(controller, state, sender, intent)))
    return (
        *(float(intent.task == task) for task in tasks),
        sender_steps / 10,
        (teammate_steps - sender_steps) / 10,
        (
            abs(player.position[0] - teammate.position[0])
            + abs(player.position[1] - teammate.position[1])
        )
        / 10,
        len(set(mine) & set(theirs)) / 10,
        float(teammate.position in mine),
        *(float(held == item) for item in items),
        *extra,
    )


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
    # Linear-gate inputs at the next eligible decision, or None with
    # ``successor``. The table gate never reads this.
    successor_inputs: LinearInputs | None = None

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
    # Linear-gate inputs at the probed decision. The table gate keys probes
    # by Features instead and never reads this.
    inputs: LinearInputs | None = None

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

    # tick -> (features, whether the gate sent, linear-gate inputs). One
    # sender per tick, so a tick holds at most one decision.
    decisions: dict[int, tuple[Features, bool, LinearInputs]]
    # rewards[tick] is the team reward from that tick's transition.
    rewards: list[int]

    def outcome(self, tick):
        """Cut the episode at the next eligible decision after ``tick``."""
        for end in range(tick + 1, len(self.rewards)):
            if end in self.decisions:
                successor, _, successor_inputs = self.decisions[end]
                break
        else:
            end, successor, successor_inputs = len(self.rewards), None, None
        rewards = tuple(
            (offset, reward)
            for offset, reward in enumerate(self.rewards[tick:end])
            if reward
        )
        return Outcome(end - tick, successor, rewards, successor_inputs)


def rollout(
    controller,
    seed,
    rate,
    override: tuple[int, bool] | None = None,
    visibility=False,
    recipe=False,
):
    """Run one episode with epsilon-style random sending at eligible conflicts.

    ``rate`` is the send probability at each eligible decision. ``override``
    forces one decision ``(tick, sent)``. Replaying a seed with the opposite
    choice at one tick gives the paired branch. ``visibility`` and
    ``recipe`` record the longer features; they do not change any decision,
    since eligibility and the random draws do not depend on them.
    """
    rng = Random(f"training-rollout:{seed}")
    trajectory = Rollout({}, [])

    def send(controller, state, sender, intent):
        features = send_features(controller, state, sender, intent, visibility, recipe)
        # Draw on every call, eligible or not, so the paired branches use the
        # same random numbers at the same ticks after they diverge.
        draw = rng.random()
        if features is None:
            return False

        tick = state.timestep
        decision = draw < rate
        if override is not None and tick == override[0]:
            decision = override[1]
        trajectory.decisions[tick] = (
            features,
            decision,
            linear_inputs(controller, state, sender, intent),
        )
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
        features, sent, inputs = original.decisions[tick]
        silence, send = (alternate, original) if sent else (original, alternate)
        silence, send = silence.outcome(tick), send.outcome(tick)
        if project is not None:
            features = project(features)
            silence, send = (
                Outcome(
                    outcome.elapsed,
                    None if outcome.successor is None else project(outcome.successor),
                    outcome.rewards,
                    outcome.successor_inputs,
                )
                for outcome in (silence, send)
            )
        remaining = HORIZON - tick
        probes[time_bin(remaining), features].append(Probe(remaining, silence, send, inputs))
    return probes


def fit_send_policy(probes, cost: float, visibility=False, recipe=False) -> SendPolicy:
    """Fit Q with undiscounted Bellman targets, starting at the end of the episode.

    ``values[t][x]`` holds ``(Q_silent, Q_send)`` for ``t`` ticks left. ``t = 1``
    (the final tick) stays empty because the gate never sends there.
    ``visibility`` and ``recipe`` must match the features the probes are
    keyed by.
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
        features = send_features(controller, state, sender, intent, visibility, recipe)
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


# Fitted Q-iteration for the linear gate.
LINEAR_RIDGE = 1.0
LINEAR_MAX_ITERATIONS = 500
LINEAR_TOLERANCE = 1e-3


def linear_row(inputs: LinearInputs, remaining: int) -> np.ndarray:
    """Design row: the recorded inputs, time left (linear and squared), bias.

    Reward-to-go shrinks as the episode runs out, so time enters as two
    inputs rather than as a table index.
    """
    left = remaining / HORIZON
    return np.array([*inputs, left, left * left, 1.0])


def fit_linear_send_policy(probes, cost: float, names=LINEAR_INPUTS) -> SendPolicy:
    """Approximate Q-learning: Q(t, x, a) = w_a . phi(t, x), by fitted Q-iteration.

    Uses the same paired probes as fit_send_policy, each at the time it was
    recorded. Each iteration computes every branch's Bellman target

        y = rewards up to the next eligible decision
            + max(Q(t', x', silent), Q(t', x', send) - cost)

    from the current weights, then refits w_silent and w_send by ridge
    regression on those targets. It stops when no fitted Q moves by more than
    LINEAR_TOLERANCE, or after LINEAR_MAX_ITERATIONS. Unlike the table, the
    weights give a value for any successor, so nothing falls back to a
    baseline. The gate sends when Q(send) - cost > Q(silent).

    ``names`` labels the inputs in ``weights``: linear_input_names of the
    kitchen the probes were recorded in.
    """
    samples = [probe for group in probes.values() for probe in group]
    if not samples:
        def never(controller, state, sender, intent):
            return False

        never.fit_stats = {"probes": 0, "iterations": 0, "converged": True}
        never.weights = None
        return never

    rows = np.array([linear_row(p.inputs, p.remaining) for p in samples])
    width = rows.shape[1]
    if width != len(names) + 3:
        raise ValueError(f"{width - 3} inputs per probe, but {len(names)} names")
    # Normal equations with a ridge penalty, solved once per iteration.
    gram = rows.T @ rows + LINEAR_RIDGE * np.eye(width)

    def branch_terms(outcomes):
        """Rewards, successor rows and a mask of which branches bootstrap."""
        rewards = np.array(
            [
                sum(amount for offset, amount in o.rewards if offset < p.remaining)
                for p, o in zip(samples, outcomes)
            ],
            dtype=float,
        )
        successors = np.zeros((len(samples), width))
        bootstrap = np.zeros(len(samples), dtype=bool)
        for i, (p, o) in enumerate(zip(samples, outcomes)):
            next_remaining = p.remaining - o.elapsed
            # Same rule as the table: no bootstrap after the horizon or on the
            # final tick, where the gate never sends.
            if o.successor_inputs is not None and next_remaining > 1:
                successors[i] = linear_row(o.successor_inputs, next_remaining)
                bootstrap[i] = True
        return rewards, successors, bootstrap

    silent_terms = branch_terms([p.silence for p in samples])
    send_terms = branch_terms([p.send for p in samples])

    weights_silent = np.zeros(width)
    weights_send = np.zeros(width)
    previous = np.zeros((len(samples), 2))
    converged = False
    for iteration in range(1, LINEAR_MAX_ITERATIONS + 1):
        targets = []
        for rewards, successors, bootstrap in (silent_terms, send_terms):
            # Greedy (off-policy) bootstrap over both actions at x'.
            future = np.maximum(
                successors @ weights_silent, successors @ weights_send - cost
            )
            targets.append(rewards + np.where(bootstrap, future, 0.0))
        weights_silent = np.linalg.solve(gram, rows.T @ targets[0])
        weights_send = np.linalg.solve(gram, rows.T @ targets[1])
        current = np.column_stack([rows @ weights_silent, rows @ weights_send])
        change = float(np.max(np.abs(current - previous)))
        previous = current
        if change < LINEAR_TOLERANCE:
            converged = True
            break

    def send(controller, state, sender, intent):
        inputs = linear_inputs(controller, state, sender, intent)
        if inputs is None:
            return False
        row = linear_row(inputs, HORIZON - state.timestep)
        # Greedy action. Ties stay silent.
        return float(row @ weights_send) - cost > float(row @ weights_silent)

    send.fit_stats = {
        "probes": len(samples),
        "iterations": iteration,
        "converged": converged,
        "last_change": change,
    }
    # Named weights for inspection: which inputs favor sending.
    names = (*names, "time_left", "time_left_squared", "bias")
    send.weights = {
        "silent": dict(zip(names, map(float, weights_silent))),
        "send": dict(zip(names, map(float, weights_send))),
    }
    return send

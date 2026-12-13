"""Refit the learned send gate for the 2v2 eavesdropping kitchen, per (cost, p).

The gate, its features and the Q fit are the two-player ones from
``learned.py``. Only the episodes change: training rollouts and evaluations
run ``versus.run_versus_episode`` at a leak rate ``p``, and the reward the Q
fit sees is team A's own reward. Probes depend on ``p`` but not on the
message cost, so they are collected once per ``p`` and refit per cost.

Conditions per (cost, p): silent, always-send, the heuristic, the learned
gate (gate D), Gate E (the linear gate, fit on the same replays), and for
each fitted gate a random gate matched to its message budget on the
calibration seeds, all scored on the held-out seeds.
"""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from experiments import (
    CALIBRATION_SEEDS,
    HELD_OUT_SEEDS,
    RANDOM_REPEATS,
    compare_paired,
    eligible_random_policy,
    iqm,
    match_message_budget,
    summarize,
)
from learned import (
    DEFAULT_COSTS,
    EXPLORATION_RATES,
    PROBES_PER_EPISODE,
    TRAINING_SEEDS,
    Probe,
    Rollout,
    fit_linear_send_policy,
    fit_send_policy,
    linear_input_names,
    linear_inputs,
    send_features,
    time_bin,
)
from pilot import HORIZON, always_send, conflict_rule, silent
from versus import LEAK_RATES, TEAM, _controller, run_versus_episode

# The two-player cost grid. One (cost, p) took 83 s on 7 workers after
# 107 s of probe collection per p, so the full grid takes about 30 minutes.
VERSUS_COSTS = DEFAULT_COSTS
GATES = (
    "silent",
    "always_send",
    "conflict_rule",
    "learned",
    "random_matched_to_learned",
    "learned_linear",
    "random_matched_to_learned_linear",
)
# Conditions refit at every (cost, p), and so stored at every cost.
FITTED = ("learned", "random_matched_to_learned", "learned_linear", "random_matched_to_learned_linear")
# Per-episode metrics summarized for every condition.
METRICS = (
    "own_return",
    "own_orders",
    "opponent_return",
    "messages_sent",
    "messages_overheard",
    "snipes",
    "soups_stolen",
)
# Paired comparisons at every (cost, p): (trial, baseline).
COMPARISONS = (
    ("learned", "conflict_rule"),
    ("learned", "silent"),
    ("learned", "always_send"),
    ("learned", "random_matched_to_learned"),
    ("conflict_rule", "silent"),
    ("learned_linear", "conflict_rule"),
    ("learned_linear", "silent"),
    ("learned_linear", "always_send"),
    ("learned_linear", "random_matched_to_learned_linear"),
    ("learned_linear", "learned"),
)


# How a decision is scoped. "tick": every eligible tick is its own decision,
# as in the two-player experiment. "announcement": one decision covers every
# repeat of the same intent by the same agent (see announcement_gate).
DECISIONS = ("announcement", "tick")


def announcement_gate(choose):
    """Wrap a per-decision choice so it holds for a whole announcement.

    An announcement is a run of one team A agent's sender ticks with the same
    intent (task and target). It ends on that agent's first sender tick with
    a different intent, including None while stepping aside. The choice is
    made at the announcement's first eligible tick and repeated at every later
    eligible tick of the same announcement. Ineligible ticks stay silent, as
    in every gate.

    ``choose(controller, state, sender, intent, features, starts)`` is called
    on every tick, so a gate that draws random numbers draws the same way
    whatever it decides. Its return value is used only when ``starts``.
    Returns a SendPolicy. Build a fresh one per episode.
    """
    current = {}

    def send(controller, state, sender, intent):
        features = send_features(controller, state, sender, intent)
        entry = current.get(sender)
        if entry is None or entry[0] != intent:
            entry = current[sender] = [intent, None]
        starts = features is not None and entry[1] is None
        choice = choose(controller, state, sender, intent, features, starts)
        if features is None:
            return False
        if starts:
            entry[1] = bool(choice)
        return entry[1]

    send.current = current
    return send


def versus_rollout(
    controller, seed, rate, leak_rate, override=None, decision="announcement",
    record_sends=False,
):
    """learned.rollout on the 2v2 kitchen, recording team A's own reward.

    ``rate`` is the send probability at each decision and ``override``
    forces the decision at one tick, ``(tick, sent)``, as in
    learned.rollout. ``trajectory.decisions`` holds only decisions: with
    ``decision="announcement"`` that is each announcement's first eligible
    tick, and the forced choice covers the whole announcement. The Q fit
    then cuts each transition at the next announcement, by either agent.
    ``trajectory.messages[tick]`` is 1 when team A sent a message that tick.
    With ``record_sends``, ``trajectory.sends`` maps every tick to
    (sender, intent, eligible, sent).
    """
    rng = Random(f"training-rollout:{seed}")
    trajectory = Rollout({}, [])
    trajectory.messages = []
    trajectory.sends = {}

    def choose(controller, state, sender, intent, features, starts):
        # Draw on every call so paired branches share later draws.
        draw = rng.random()
        if not starts:
            return False
        tick = state.timestep
        choice = draw < rate
        if override is not None and tick == override[0]:
            choice = override[1]
        trajectory.decisions[tick] = (
            features,
            choice,
            linear_inputs(controller, state, sender, intent),
        )
        return choice

    if decision == "announcement":
        gate = announcement_gate(choose)
    else:
        def gate(controller, state, sender, intent):
            features = send_features(controller, state, sender, intent)
            return choose(controller, state, sender, intent, features, features is not None)

    def send(controller, state, sender, intent):
        sent = gate(controller, state, sender, intent)
        if record_sends:
            eligible = send_features(controller, state, sender, intent) is not None
            trajectory.sends[state.timestep] = (sender, intent, eligible, sent)
        return sent

    def record(tick):
        trajectory.rewards.append(sum(tick["rewards"][i] for i in TEAM))
        trajectory.messages.append(int(tick["message"] is not None))

    run_versus_episode(controller, seed, send, leak_rate, observe_tick=record)
    return trajectory


def _original(job):
    seed, rate, leak_rate, decision = job
    return versus_rollout(_controller(), seed, rate, leak_rate, decision=decision)


def _alternate(job):
    seed, rate, leak_rate, decision, tick, sent = job
    return versus_rollout(
        _controller(), seed, rate, leak_rate, override=(tick, sent), decision=decision
    )


def collect_versus_replays(
    leak_rate, seeds=TRAINING_SEEDS, pool=None, decision="announcement"
):
    """The paired replays of learned.collect_send_probes, on the 2v2 kitchen.

    Original rollouts run first, then the probed ticks are sampled in seed
    order with the same Random(0) stream as learned.collect_send_probes,
    then the alternate branches run. The result is the same with or without
    a pool. Returns (tick, features, silent rollout, send rollout) per probe;
    probes_from_replays turns them into probes for one message cost.
    """
    run = pool.map if pool is not None else map
    seeds = list(seeds)
    rates = [EXPLORATION_RATES[index % len(EXPLORATION_RATES)] for index in range(len(seeds))]
    originals = list(
        run(_original, [(s, r, leak_rate, decision) for s, r in zip(seeds, rates)])
    )
    rng = Random(0)
    jobs, keys = [], []
    for seed, rate, original in zip(seeds, rates, originals):
        for tick in rng.sample(
            list(original.decisions), min(PROBES_PER_EPISODE, len(original.decisions))
        ):
            features, sent, _ = original.decisions[tick]
            jobs.append((seed, rate, leak_rate, decision, tick, not sent))
            keys.append((original, tick, features, sent))
    alternates = run(_alternate, jobs)
    replays = []
    for (original, tick, features, sent), alternate in zip(keys, alternates):
        silence, send = (alternate, original) if sent else (original, alternate)
        replays.append((tick, features, silence, send))
    return replays


def charged(trajectory, cost):
    """The rollout with ``cost`` taken off each tick's reward per message sent."""
    return Rollout(
        trajectory.decisions,
        [reward - cost * sent for reward, sent in zip(trajectory.rewards, trajectory.messages)],
    )


def probes_from_replays(replays, cost=None):
    """Probes keyed by (time band, features), as learned.collect_send_probes.

    With ``cost=None`` the rewards are the team's own reward, and
    fit_send_policy charges the cost once on the send branch, as in the
    two-player fit. That is right when a decision sends at most one message
    before the next decision. A per-announcement decision sends every repeat
    of the announcement, and the other agent's announcement keeps sending
    too, so with a ``cost`` every message in the window is charged in the
    rewards instead, and the policy is fit with cost 0.
    """
    probes = defaultdict(list)
    for tick, features, silence, send in replays:
        if cost is not None:
            silence, send = charged(silence, cost), charged(send, cost)
        remaining = HORIZON - tick
        # Both branches share the state at ``tick``, so either holds its inputs.
        inputs = silence.decisions[tick][2]
        probes[time_bin(remaining), features].append(
            Probe(remaining, silence.outcome(tick), send.outcome(tick), inputs)
        )
    return probes


def collect_versus_probes(leak_rate, seeds=TRAINING_SEEDS, pool=None, decision="announcement"):
    """Probes at the team's own reward, for the per-tick fit."""
    return probes_from_replays(collect_versus_replays(leak_rate, seeds, pool, decision))


def fit_versus_policy(replays, cost, decision, linear=False):
    """Fit gate D, or Gate E with ``linear``, for one cost.

    See probes_from_replays for how cost is charged.
    """
    if linear:
        names = linear_input_names(_controller())

        def fit(probes, cost):
            return fit_linear_send_policy(probes, cost, names)
    else:
        fit = fit_send_policy
    if decision == "tick":
        return fit(probes_from_replays(replays), cost)
    return fit(probes_from_replays(replays, cost), 0.0)


# Set before a pool forks, so workers can run a gate that does not pickle.
_POLICIES = {}


def _evaluate_seed(job):
    name, seed, leak_rate, repeats = job
    make_policy = _POLICIES[name]
    trials = [
        asdict(run_versus_episode(_controller(), seed, make_policy(seed, repeat), leak_rate))
        for repeat in range(repeats)
    ]
    return {"seed": seed, **{key: mean(t[key] for t in trials) for key in trials[0]}}


def evaluate_versus(name, make_policy, seeds, leak_rate, repeats=1, workers=1):
    """Run a gate on each seed. Repeats are averaged per seed, as in experiments.evaluate."""
    _POLICIES[name] = make_policy
    jobs = [(name, seed, leak_rate, repeats) for seed in seeds]
    if workers > 1:
        with Pool(workers) as pool:
            episodes = pool.map(_evaluate_seed, jobs, chunksize=4)
    else:
        episodes = [_evaluate_seed(job) for job in jobs]
    keys = [key for key in episodes[0] if key != "seed"]
    return {
        "means": {key: mean(e[key] for e in episodes) for key in keys},
        "iqms": {key: iqm(e[key] for e in episodes) for key in keys},
        "episodes": episodes,
    }


def by_seed(condition, metric, cost=0.0):
    """Per-seed values; ``own_adjusted`` is own reward minus cost per message."""
    if metric == "own_adjusted":
        return {
            e["seed"]: e["own_return"] - cost * e["messages_sent"] for e in condition["episodes"]
        }
    return {e["seed"]: e[metric] for e in condition["episodes"]}


def learned_gate(policy, decision):
    """Policy factory for a fitted gate, committed per announcement if asked."""
    if decision == "tick":
        return lambda *_: policy

    def choose(controller, state, sender, intent, features, starts):
        return starts and policy(controller, state, sender, intent)

    return lambda *_: announcement_gate(choose)


def random_gate(rate, decision):
    """Random gate with the learned gate's eligibility and decision scope."""
    if decision == "tick":
        return eligible_random_policy(rate)

    def make_policy(seed, repeat):
        # The same stream as experiments.random_policy, one draw per tick.
        rng = Random(f"random-send:{seed}:{repeat}")

        def choose(controller, state, sender, intent, features, starts):
            return rng.random() < rate

        return announcement_gate(choose)

    return make_policy


def run_leak_rate(
    leak_rate, costs, workers, silent_condition=None, log=print, decision="announcement"
):
    """Collect probes at one leak rate, then fit and evaluate every cost."""
    timings = {}
    start = perf_counter()
    with Pool(workers) as pool:
        replays = collect_versus_replays(leak_rate, pool=pool, decision=decision)
    timings["collect_probes"] = perf_counter() - start
    log(f"p={leak_rate}: {len(replays)} probes in {timings['collect_probes']:.0f}s")

    start = perf_counter()
    fixed = {
        "always_send": evaluate_versus(
            "always_send", lambda *_: always_send, HELD_OUT_SEEDS, leak_rate, workers=workers
        ),
        "conflict_rule": evaluate_versus(
            "conflict_rule", lambda *_: conflict_rule, HELD_OUT_SEEDS, leak_rate, workers=workers
        ),
    }
    # Silent sends nothing, so it is the same at every leak rate.
    fixed["silent"] = silent_condition or evaluate_versus(
        "silent", lambda *_: silent, HELD_OUT_SEEDS, leak_rate, workers=workers
    )
    timings["fixed_gates"] = perf_counter() - start

    message_cache = {}

    def messages_at_rate(rate):
        if rate not in message_cache:
            message_cache[rate] = evaluate_versus(
                f"random-calibration-{rate}",
                random_gate(rate, decision),
                CALIBRATION_SEEDS,
                leak_rate,
                repeats=RANDOM_REPEATS,
                workers=workers,
            )["means"]["messages_sent"]
        return message_cache[rate]

    def gate_and_matched_random(policy, name):
        """Held-out runs of a fitted gate and its budget-matched random gate."""
        calibration = evaluate_versus(
            f"{name}-calibration",
            learned_gate(policy, decision),
            CALIBRATION_SEEDS,
            leak_rate,
            workers=workers,
        )
        target = calibration["means"]["messages_sent"]
        rate, matched = match_message_budget(messages_at_rate, target)
        gate = evaluate_versus(
            name, learned_gate(policy, decision), HELD_OUT_SEEDS, leak_rate, workers=workers
        )
        random_matched = evaluate_versus(
            f"random-{rate}",
            random_gate(rate, decision),
            HELD_OUT_SEEDS,
            leak_rate,
            repeats=RANDOM_REPEATS,
            workers=workers,
        )
        return gate, random_matched, {
            "calibrated_random_rate": rate,
            "calibration_learned_messages": target,
            "calibration_random_messages": matched,
        }

    rows = []
    for cost in costs:
        start = perf_counter()
        policy = fit_versus_policy(replays, cost, decision)
        learned, random_matched, calibration = gate_and_matched_random(policy, "learned")
        gate_e = fit_versus_policy(replays, cost, decision, linear=True)
        linear, random_linear, linear_calibration = gate_and_matched_random(
            gate_e, "learned_linear"
        )
        conditions = {
            **fixed,
            "learned": learned,
            "random_matched_to_learned": random_matched,
            "learned_linear": linear,
            "random_matched_to_learned_linear": random_linear,
        }
        rows.append(
            sweep_row(
                leak_rate, cost, (policy, gate_e), (calibration, linear_calibration),
                conditions, cost == costs[0],
            )
        )
        timings[f"cost_{cost:g}"] = perf_counter() - start
        log(f"p={leak_rate} cost={cost}: {timings[f'cost_{cost:g}']:.0f}s")
    return rows, fixed["silent"], timings


def sweep_row(leak_rate, cost, policies, calibrations, conditions, first_cost):
    """One (cost, p) row. ``policies`` and ``calibrations`` are (gate D, Gate E)."""
    metrics = ("own_adjusted",) + METRICS
    (policy, gate_e), (calibration, linear_calibration) = policies, calibrations
    return {
        "leak_rate": leak_rate,
        "message_cost": cost,
        "fit": policy.fit_stats,
        **calibration,
        "fit_linear": gate_e.fit_stats,
        "linear_weights": gate_e.weights,
        "calibrated_random_rate_linear": linear_calibration["calibrated_random_rate"],
        "calibration_learned_linear_messages": linear_calibration[
            "calibration_learned_messages"
        ],
        "calibration_random_linear_messages": linear_calibration[
            "calibration_random_messages"
        ],
        "summaries": {
            metric: {
                name: summarize(by_seed(conditions[name], metric, cost)) for name in GATES
            }
            for metric in metrics
        },
        "comparisons": {
            f"{trial}_vs_{baseline}": {
                metric: compare_paired(
                    by_seed(conditions[trial], metric, cost),
                    by_seed(conditions[baseline], metric, cost),
                )
                for metric in ("own_adjusted", "own_orders", "messages_sent", "soups_stolen")
            }
            for trial, baseline in COMPARISONS
        },
        # Per-seed episodes. The fixed gates do not change with the cost, so
        # they are stored at the first cost only, and silent only at p = 0.
        "conditions": {
            name: conditions[name]
            for name in GATES
            if name in FITTED
            or (first_cost and (name != "silent" or leak_rate == LEAK_RATES[0]))
        },
    }


def run_versus_learned(
    leak_rates=LEAK_RATES, costs=VERSUS_COSTS, workers=1, log=print, decision="announcement"
):
    results = {
        "decision": decision,
        "horizon": HORIZON,
        "training_seeds": [TRAINING_SEEDS[0], TRAINING_SEEDS[-1]],
        "calibration_seeds": [CALIBRATION_SEEDS[0], CALIBRATION_SEEDS[-1]],
        "evaluation_seeds": [HELD_OUT_SEEDS[0], HELD_OUT_SEEDS[-1]],
        "probes_per_training_episode": PROBES_PER_EPISODE,
        "training_exploration_rates": EXPLORATION_RATES,
        "random_repeats_per_seed": RANDOM_REPEATS,
        "reward_fitted": "own_return (team A)",
        "sweep": [],
    }
    silent_condition = None
    for leak_rate in leak_rates:
        rows, silent_condition, _ = run_leak_rate(
            leak_rate, costs, workers, silent_condition, log, decision
        )
        results["sweep"].extend(rows)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--leak-rates", type=float, nargs="+", default=LEAK_RATES)
    parser.add_argument("--costs", type=float, nargs="+", default=VERSUS_COSTS)
    parser.add_argument(
        "--decision", choices=DECISIONS, default=DECISIONS[0],
        help="Scope of one send decision. 'tick' reproduces the per-tick results.",
    )
    args = parser.parse_args()
    results = run_versus_learned(
        tuple(args.leak_rates),
        tuple(args.costs),
        args.workers,
        log=lambda line: print(line, file=sys.stderr, flush=True),
        decision=args.decision,
    )
    output = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

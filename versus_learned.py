"""Refit the learned send gate for the 2v2 eavesdropping kitchen, per (cost, p).

The gate, its features and the Q fit are the two-player ones from
``learned.py``. Only the episodes change: training rollouts and evaluations
run ``versus.run_versus_episode`` at a leak rate ``p``, and the reward the Q
fit sees is team A's own reward. Probes depend on ``p`` but not on the
message cost, so they are collected once per ``p`` and refit per cost.

Conditions per (cost, p): silent, always-send, the heuristic, the learned
gate and a random gate matched to the learned gate's message budget on the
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
    fit_send_policy,
    send_features,
    time_bin,
)
from pilot import HORIZON, always_send, conflict_rule, silent
from versus import LEAK_RATES, TEAM, _controller, run_versus_episode

# The two-player cost grid. One (cost, p) took 83 s on 7 workers after
# 107 s of probe collection per p, so the full grid takes about 30 minutes.
VERSUS_COSTS = DEFAULT_COSTS
GATES = ("silent", "always_send", "conflict_rule", "learned", "random_matched_to_learned")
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
)


def versus_rollout(controller, seed, rate, leak_rate, override=None):
    """learned.rollout on the 2v2 kitchen, recording team A's own reward.

    ``rate`` is the send probability at each eligible decision and
    ``override`` forces one decision ``(tick, sent)``, as in learned.rollout.
    """
    rng = Random(f"training-rollout:{seed}")
    trajectory = Rollout({}, [])

    def send(controller, state, sender, intent):
        features = send_features(controller, state, sender, intent)
        # Draw on every call so paired branches share later draws.
        draw = rng.random()
        if features is None:
            return False
        tick = state.timestep
        decision = draw < rate
        if override is not None and tick == override[0]:
            decision = override[1]
        trajectory.decisions[tick] = features, decision
        return decision

    def record(tick):
        trajectory.rewards.append(sum(tick["rewards"][i] for i in TEAM))

    run_versus_episode(controller, seed, send, leak_rate, observe_tick=record)
    return trajectory


def _original(job):
    seed, rate, leak_rate = job
    return versus_rollout(_controller(), seed, rate, leak_rate)


def _alternate(job):
    seed, rate, leak_rate, tick, sent = job
    return versus_rollout(_controller(), seed, rate, leak_rate, override=(tick, sent))


def collect_versus_probes(leak_rate, seeds=TRAINING_SEEDS, pool=None):
    """learned.collect_send_probes for the 2v2 kitchen at one leak rate.

    Original rollouts run first, then the probed ticks are sampled in seed
    order with the same Random(0) stream as learned.collect_send_probes,
    then the alternate branches run. The result is the same with or without
    a pool.
    """
    run = pool.map if pool is not None else map
    seeds = list(seeds)
    rates = [EXPLORATION_RATES[index % len(EXPLORATION_RATES)] for index in range(len(seeds))]
    originals = list(run(_original, [(s, r, leak_rate) for s, r in zip(seeds, rates)]))
    rng = Random(0)
    jobs, keys = [], []
    for seed, rate, original in zip(seeds, rates, originals):
        for tick in rng.sample(
            list(original.decisions), min(PROBES_PER_EPISODE, len(original.decisions))
        ):
            features, sent = original.decisions[tick]
            jobs.append((seed, rate, leak_rate, tick, not sent))
            keys.append((original, tick, features, sent))
    alternates = run(_alternate, jobs)
    probes = defaultdict(list)
    for (original, tick, features, sent), alternate in zip(keys, alternates):
        silence, send = (alternate, original) if sent else (original, alternate)
        remaining = HORIZON - tick
        probes[time_bin(remaining), features].append(
            Probe(remaining, silence.outcome(tick), send.outcome(tick))
        )
    return probes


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


def run_leak_rate(leak_rate, costs, workers, silent_condition=None, log=print):
    """Collect probes at one leak rate, then fit and evaluate every cost."""
    timings = {}
    start = perf_counter()
    with Pool(workers) as pool:
        probes = collect_versus_probes(leak_rate, pool=pool)
    timings["collect_probes"] = perf_counter() - start
    log(f"p={leak_rate}: {sum(map(len, probes.values()))} probes in {timings['collect_probes']:.0f}s")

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
                eligible_random_policy(rate),
                CALIBRATION_SEEDS,
                leak_rate,
                repeats=RANDOM_REPEATS,
                workers=workers,
            )["means"]["messages_sent"]
        return message_cache[rate]

    rows = []
    for cost in costs:
        start = perf_counter()
        policy = fit_send_policy(probes, cost)
        calibration = evaluate_versus(
            "learned-calibration", lambda *_: policy, CALIBRATION_SEEDS, leak_rate, workers=workers
        )
        target = calibration["means"]["messages_sent"]
        rate, matched = match_message_budget(messages_at_rate, target)
        conditions = {
            **fixed,
            "learned": evaluate_versus(
                "learned", lambda *_: policy, HELD_OUT_SEEDS, leak_rate, workers=workers
            ),
            "random_matched_to_learned": evaluate_versus(
                f"random-{rate}",
                eligible_random_policy(rate),
                HELD_OUT_SEEDS,
                leak_rate,
                repeats=RANDOM_REPEATS,
                workers=workers,
            ),
        }
        rows.append(
            sweep_row(
                leak_rate, cost, policy, rate, target, matched, conditions, cost == costs[0]
            )
        )
        timings[f"cost_{cost:g}"] = perf_counter() - start
        log(f"p={leak_rate} cost={cost}: {timings[f'cost_{cost:g}']:.0f}s")
    return rows, fixed["silent"], timings


def sweep_row(leak_rate, cost, policy, rate, target, matched, conditions, first_cost):
    metrics = ("own_adjusted",) + METRICS
    return {
        "leak_rate": leak_rate,
        "message_cost": cost,
        "fit": policy.fit_stats,
        "calibrated_random_rate": rate,
        "calibration_learned_messages": target,
        "calibration_random_messages": matched,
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
            if name in ("learned", "random_matched_to_learned")
            or (first_cost and (name != "silent" or leak_rate == LEAK_RATES[0]))
        },
    }


def run_versus_learned(leak_rates=LEAK_RATES, costs=VERSUS_COSTS, workers=1, log=print):
    results = {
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
            leak_rate, costs, workers, silent_condition, log
        )
        results["sweep"].extend(rows)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--leak-rates", type=float, nargs="+", default=LEAK_RATES)
    parser.add_argument("--costs", type=float, nargs="+", default=VERSUS_COSTS)
    args = parser.parse_args()
    results = run_versus_learned(
        tuple(args.leak_rates),
        tuple(args.costs),
        args.workers,
        log=lambda line: print(line, file=sys.stderr, flush=True),
    )
    output = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

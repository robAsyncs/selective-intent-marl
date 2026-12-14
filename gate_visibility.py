"""Refit gate D at each observation level, with and without visibility features.

The kitchen is the two-recipe kitchen with the public nearest-task script and
the primary script (set_down and fetch_limit). Every condition watches the
teammate at the level's observe_level (see experiments.OBSERVABILITY_LEVELS),
so "watching" is the silent gate. At each level, gate D is fit on training
seeds 1000-1999 at every message cost twice: with the visibility features of
learned.visibility_features, and without them (the original features) as an
ablation. Both fits share the same training rollouts, recorded once with the
longer features and projected for the ablation. The random gate is matched
to the visibility gate's calibration budget with the learned gate's
eligibility, as in the learned experiment. Gate E (the linear gate) is fit
on the same probes at every cost, with the two-recipe and visibility inputs
of learned.linear_input_names, and gets its own matched random gate.
Everything is evaluated on held-out seeds 2000-2499.

    python gate_visibility.py --workers 6 --output gate-visibility-results.json
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from experiments import (
    CALIBRATION_SEEDS,
    EXPLORATION_RATES,
    HELD_OUT_SEEDS,
    OBSERVABILITY_LEVELS,
    PROBES_PER_EPISODE,
    RANDOM_REPEATS,
    TIME_BIN_WIDTH,
    TRAINING_SEEDS,
    calibrated_message_counts,
    compare_metric,
    compare_rewards,
    eligible_random_policy,
    evaluate,
    gate_and_matched_random,
    match_message_budget,
    metric_by_seed,
    summarize,
    adjusted_returns,
)
from learned import (
    collect_send_probes,
    fit_linear_send_policy,
    fit_send_policy,
    linear_input_names,
    rollout,
)
from pilot import HORIZON, PRIMARY_SCRIPT, always_send, conflict_rule, make_controller, silent

LAYOUT = "two_recipe"
# Message costs: the custom-kitchen sweep grid. One (level, cost) cell took
# about 9 minutes on one process, after 3 minutes of rollouts per level on 6
# workers, so the full grid takes about an hour on 6 workers.
COSTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
# Episode counts summarized and compared for every condition.
METRICS = ("completed_orders", "messages_sent", "ruined_soups", "blocked_moves")
# Per-seed values kept in the results for the gates fitted at each cost.
PER_SEED_METRICS = ("team_return", "completed_orders", "messages_sent", "ruined_soups")
# Paired comparisons at every (level, cost). The primary one is learned
# minus the matched random gate on completed orders at view range 1.
COMPARISONS = (
    ("learned", "random_matched_to_learned"),
    ("learned", "learned_without_visibility"),
    ("learned", "conflict_rule"),
    ("learned", "watching"),
    ("learned", "always_send"),
    ("learned_without_visibility", "random_matched_to_learned"),
    ("learned_without_visibility", "watching"),
    ("always_send", "watching"),
    ("conflict_rule", "watching"),
    ("learned_linear", "random_matched_to_learned_linear"),
    ("learned_linear", "learned"),
    ("learned_linear", "conflict_rule"),
    ("learned_linear", "watching"),
    ("learned_linear", "always_send"),
)


def level_controller(level):
    """The watching controller for one OBSERVABILITY_LEVELS label."""
    observe_level, view_range = OBSERVABILITY_LEVELS[level]
    return make_controller(
        LAYOUT, observe=True, observe_level=observe_level, view_range=view_range
    )


# This worker process's controllers, by level. Every level uses the same
# kitchen, so the simulator's class-level recipe settings never change.
_controllers = {}
_message_counts = {}


def controller_for(level):
    if level not in _controllers:
        _controllers[level] = level_controller(level)
    return _controllers[level]


def _rollout_job(level, seed, rate, override):
    return rollout(controller_for(level), seed, rate, override, visibility=True)


def _baselines_job(level):
    controller = controller_for(level)
    return {
        "watching": evaluate(controller, HELD_OUT_SEEDS, lambda *_: silent),
        "always_send": evaluate(controller, HELD_OUT_SEEDS, lambda *_: always_send),
        "conflict_rule": evaluate(controller, HELD_OUT_SEEDS, lambda *_: conflict_rule),
    }


def per_seed(condition):
    """A condition's per-seed values of PER_SEED_METRICS, to keep the file small."""
    return {
        metric: metric_by_seed(condition, metric) for metric in PER_SEED_METRICS
    }


def cost_row(level, probes, ablation_probes, baselines, cost):
    """Fit the gates at one (level, cost), budget-match random, evaluate, compare."""
    controller = controller_for(level)
    if level not in _message_counts:
        _message_counts[level] = calibrated_message_counts(controller)
    policy = fit_send_policy(probes, cost, visibility=True)
    ablation = fit_send_policy(ablation_probes, cost)
    learned = evaluate(controller, HELD_OUT_SEEDS, lambda *_: policy)
    # The rate comes from calibration seeds; the target is the learned gate's
    # held-out message count (see experiments.gate_and_matched_random).
    target = learned["means"]["messages_sent"]
    rate, matched = match_message_budget(_message_counts[level], target)
    gate_e = fit_linear_send_policy(probes, cost, linear_input_names(controller))
    linear, random_linear, linear_rate, linear_target, linear_matched = (
        gate_and_matched_random(controller, gate_e, _message_counts[level])
    )
    conditions = {
        **baselines,
        "learned": learned,
        "learned_without_visibility": evaluate(
            controller, HELD_OUT_SEEDS, lambda *_: ablation
        ),
        "random_matched_to_learned": evaluate(
            controller, HELD_OUT_SEEDS, eligible_random_policy(rate), repeats=RANDOM_REPEATS
        ),
        "learned_linear": linear,
        "random_matched_to_learned_linear": random_linear,
    }
    return {
        "message_cost": cost,
        "fit": policy.fit_stats,
        "fit_without_visibility": ablation.fit_stats,
        "calibrated_random_rate": rate,
        "held_out_learned_messages": target,
        "calibration_random_messages": matched,
        "fit_linear": gate_e.fit_stats,
        "linear_weights": gate_e.weights,
        "calibrated_random_rate_linear": linear_rate,
        "held_out_learned_linear_messages": linear_target,
        "calibration_random_linear_messages": linear_matched,
        "adjusted_return": {
            name: summarize(adjusted_returns(condition, cost))
            for name, condition in conditions.items()
        },
        "summaries": {
            metric: {
                name: summarize(metric_by_seed(condition, metric))
                for name, condition in conditions.items()
            }
            for metric in METRICS
        },
        "comparisons": {
            f"{trial}_vs_{base}": {
                "adjusted_return": compare_rewards(conditions[trial], conditions[base], cost),
                **{
                    metric: compare_metric(conditions[trial], conditions[base], metric)
                    for metric in METRICS
                },
            }
            for trial, base in COMPARISONS
        },
        "per_seed": {
            name: per_seed(conditions[name])
            for name in (
                "learned",
                "learned_without_visibility",
                "random_matched_to_learned",
                "learned_linear",
                "random_matched_to_learned_linear",
            )
        },
    }


def collect_level_probes(pool, level):
    """Probes with and without visibility from one set of training rollouts."""
    recorded = {}

    def run_rollouts(jobs):
        missing = [job for job in jobs if job not in recorded]
        done = pool.starmap(_rollout_job, [(level, *job) for job in missing], chunksize=8)
        recorded.update(zip(missing, done))
        return [recorded[job] for job in jobs]

    probes = collect_send_probes(None, run_rollouts)
    ablation = collect_send_probes(None, run_rollouts, project=lambda features: features[:3])
    return probes, ablation


def run(levels=tuple(OBSERVABILITY_LEVELS), costs=COSTS, workers=1):
    results = {
        "layout": LAYOUT,
        "horizon": HORIZON,
        "training_seeds": list(TRAINING_SEEDS),
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "probes_per_training_episode": PROBES_PER_EPISODE,
        "training_exploration_rates": EXPLORATION_RATES,
        "training_time_bin_width": TIME_BIN_WIDTH,
        "random_repeats_per_seed": RANDOM_REPEATS,
        "random_matched_to_learned_eligibility": "same_as_learned",
        "controller_options": {**PRIMARY_SCRIPT, "observe": True},
        "levels": {
            level: {"observe_level": OBSERVABILITY_LEVELS[level][0],
                    "view_range": OBSERVABILITY_LEVELS[level][1]}
            for level in levels
        },
        "visibility_features": ["in_view", "item_visible", "prediction_covers"],
        "linear_inputs": {
            level: list(linear_input_names(level_controller(level))) for level in levels
        },
        "results": {},
    }
    with Pool(workers) as pool:
        baselines = {level: pool.apply_async(_baselines_job, (level,)) for level in levels}
        probes = {level: collect_level_probes(pool, level) for level in levels}
        baselines = {level: job.get() for level, job in baselines.items()}
        cells = [(level, cost) for level in levels for cost in costs]
        rows = pool.starmap(
            cost_row,
            [(level, *probes[level], baselines[level], cost) for level, cost in cells],
            chunksize=1,
        )
    for level in levels:
        results["results"][level] = {
            "training_probes": sum(len(samples) for samples in probes[level][0].values()),
            "training_states": len(probes[level][0]),
            "training_states_without_visibility": len(probes[level][1]),
            "baselines": baselines[level],
            "cost_sweep": [row for (name, _), row in zip(cells, rows) if name == level],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", choices=tuple(OBSERVABILITY_LEVELS))
    parser.add_argument("--costs", type=float, nargs="+")
    parser.add_argument("--workers", type=int, default=1, help="At most 6 for now.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run(
        tuple(args.levels or OBSERVABILITY_LEVELS),
        tuple(COSTS if args.costs is None else args.costs),
        args.workers,
    )
    output = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

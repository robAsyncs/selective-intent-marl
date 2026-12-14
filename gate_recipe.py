"""Refit gate D at each observation level with the opt-in recipe features.

Same design as gate_visibility.py: the two-recipe kitchen with the public
nearest-task script and the primary script (set_down and fetch_limit), and a
watching receiver at each level's observe_level (see
experiments.OBSERVABILITY_LEVELS), so "watching" is the silent gate. At each
level gate D is fit on training seeds 1000-1999 at every message cost three
times, from one set of training rollouts recorded with the visibility and
recipe features and projected for the other two fits:

- "learned": the original features plus learned.recipe_features (the
  sender intent's recipe, whether the conflict is a mixing race, and whether
  a pot holds a mixed soup);
- "learned_visibility_recipe": the visibility flags as well;
- "learned_original": the original features (task, steps, lead), as an
  ablation.

The random gate has the learned gate's eligibility and is matched to the
recipe gate's message budget on calibration seeds 100-199. Everything is
evaluated on held-out seeds 2000-2499. Gate E (approximate Q) is not run on
this design.

    python gate_recipe.py --workers 4 --output gate-recipe-results.json
"""

import argparse
import json
from collections import Counter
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
    adjusted_returns,
    calibrated_message_counts,
    compare_metric,
    compare_rewards,
    eligible_random_policy,
    evaluate,
    match_message_budget,
    metric_by_seed,
    summarize,
)
from gate_visibility import COSTS, LAYOUT, PER_SEED_METRICS, _baselines_job, controller_for
from learned import collect_send_probes, fit_send_policy, rollout
from pilot import HORIZON, PRIMARY_SCRIPT

METRICS = ("completed_orders", "messages_sent", "ruined_soups", "blocked_moves")
# Recorded features are (task, steps, lead, three visibility flags, three
# recipe entries). Each fit keys its probes by one projection.
PROJECTIONS = {
    "learned": lambda features: features[:3] + features[6:],
    "learned_visibility_recipe": None,
    "learned_original": lambda features: features[:3],
}
FIT_OPTIONS = {
    "learned": {"recipe": True},
    "learned_visibility_recipe": {"visibility": True, "recipe": True},
    "learned_original": {},
}
GATES = tuple(PROJECTIONS)
# Paired comparisons at every (level, cost). Pre-registered primary: learned
# minus conflict_rule on orders at view_1 and blind, and learned minus the
# matched random gate on orders at every level. Secondary: learned minus
# learned_original.
COMPARISONS = (
    ("learned", "conflict_rule"),
    ("learned", "random_matched_to_learned"),
    ("learned", "learned_original"),
    ("learned", "learned_visibility_recipe"),
    ("learned", "watching"),
    ("learned", "always_send"),
    ("learned_original", "conflict_rule"),
    ("learned_original", "random_matched_to_learned"),
    ("learned_visibility_recipe", "conflict_rule"),
    ("conflict_rule", "always_send"),
)

_message_counts = {}


def _rollout_job(level, seed, rate, override):
    return rollout(
        controller_for(level), seed, rate, override, visibility=True, recipe=True
    )


def per_seed(condition):
    return {metric: metric_by_seed(condition, metric) for metric in PER_SEED_METRICS}


def cost_row(level, probes, baselines, cost):
    """Fit every gate at one (level, cost), budget-match random, evaluate, compare."""
    controller = controller_for(level)
    if level not in _message_counts:
        _message_counts[level] = calibrated_message_counts(controller)
    policies = {
        name: fit_send_policy(probes[name], cost, **FIT_OPTIONS[name]) for name in GATES
    }
    gates = {
        name: evaluate(controller, HELD_OUT_SEEDS, lambda *_, p=policy: p)
        for name, policy in policies.items()
    }
    # The rate comes from calibration seeds; the target is the learned gate's
    # held-out message count (see experiments.gate_and_matched_random).
    target = gates["learned"]["means"]["messages_sent"]
    rate, matched = match_message_budget(_message_counts[level], target)
    conditions = {
        **baselines,
        **gates,
        "random_matched_to_learned": evaluate(
            controller, HELD_OUT_SEEDS, eligible_random_policy(rate), repeats=RANDOM_REPEATS
        ),
    }
    return {
        "message_cost": cost,
        "fit": {name: policy.fit_stats for name, policy in policies.items()},
        "calibrated_random_rate": rate,
        "held_out_learned_messages": target,
        "calibration_random_messages": matched,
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
            for name in (*GATES, "random_matched_to_learned")
        },
    }


def collect_level_probes(pool, level):
    """Probes for every gate from one set of training rollouts."""
    recorded = {}

    def run_rollouts(jobs):
        missing = [job for job in jobs if job not in recorded]
        done = pool.starmap(_rollout_job, [(level, *job) for job in missing], chunksize=8)
        recorded.update(zip(missing, done))
        return [recorded[job] for job in jobs]

    return {
        name: collect_send_probes(None, run_rollouts, project=project)
        for name, project in PROJECTIONS.items()
    }


def decision_census(probes):
    """Probed training decisions by (task, recipe, mixing race, mixed pot)."""
    counts = Counter()
    for (_, features), samples in probes.items():
        counts[features[0], *features[-3:]] += len(samples)
    return [
        {"task": task, "recipe": recipe, "mixing_race": mixing, "mixed_pot": mixed,
         "probes": count}
        for (task, recipe, mixing, mixed), count in sorted(counts.items(), key=str)
    ]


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
        "random_matched_to": "learned (recipe features)",
        "controller_options": {**PRIMARY_SCRIPT, "observe": True},
        "levels": {
            level: {"observe_level": OBSERVABILITY_LEVELS[level][0],
                    "view_range": OBSERVABILITY_LEVELS[level][1]}
            for level in levels
        },
        "recipe_features": ["recipe", "mixing_race", "mixed_pot"],
        "visibility_features": ["in_view", "item_visible", "prediction_covers"],
        "gates": {
            "learned": "task, steps, lead + recipe features",
            "learned_visibility_recipe": "task, steps, lead + visibility + recipe features",
            "learned_original": "task, steps, lead (projection ablation)",
        },
        "gate_e_approximate_q": "not run on this design",
        "results": {},
    }
    with Pool(workers) as pool:
        baselines = {level: pool.apply_async(_baselines_job, (level,)) for level in levels}
        probes = {level: collect_level_probes(pool, level) for level in levels}
        baselines = {level: job.get() for level, job in baselines.items()}
        cells = [(level, cost) for level in levels for cost in costs]
        rows = pool.starmap(
            cost_row,
            [(level, probes[level], baselines[level], cost) for level, cost in cells],
            chunksize=1,
        )
    for level in levels:
        level_probes = probes[level]
        results["results"][level] = {
            "training_probes": sum(map(len, level_probes["learned"].values())),
            "training_states": {name: len(level_probes[name]) for name in GATES},
            "training_decisions_by_recipe": decision_census(level_probes["learned"]),
            "baselines": baselines[level],
            "cost_sweep": [row for (name, _), row in zip(cells, rows) if name == level],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", choices=tuple(OBSERVABILITY_LEVELS))
    parser.add_argument("--costs", type=float, nargs="+")
    parser.add_argument("--workers", type=int, default=1, help="At most 4 on a shared machine.")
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

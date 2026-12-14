"""Evaluate selective send policies on paired Overcooked scenarios."""

import argparse
import json
import sys
from dataclasses import asdict
from functools import cache
from math import isfinite
from multiprocessing import Pool
from pathlib import Path
from random import Random
from statistics import mean

from learned import (
    DEFAULT_COSTS,
    EXPLORATION_RATES,
    PROBES_PER_EPISODE,
    TIME_BIN_WIDTH,
    TRAINING_SEEDS,
    collect_send_probes,
    fit_linear_send_policy,
    linear_input_names,
    fit_send_policy,
    rollout,
    send_features,
)
from pilot import (
    HORIZON,
    LAYOUTS,
    CONTROL_LAYOUTS,
    PRIMARY_SCRIPT,
    SCENARIOS,
    TWO_RECIPE_LAYOUTS,
    always_send,
    conflict_rule,
    make_controller,
    run_episode,
    silent,
)

# Seed ranges never overlap: calibration 100-199, training 1000-1999 (see
# learned.py), held-out evaluation 2000-2499. The heuristic experiment
# evaluates on the pilot seeds 0-23.
CALIBRATION_SEEDS = range(100, 200)
# Random gates are averaged over this many runs per seed to reduce their noise.
RANDOM_REPEATS = 8
# Bisection steps when matching a random gate's message budget. Twelve steps
# resolve the rate to 1/4096, about 0.04 messages per episode at the low
# rates where eight steps (1/256) left gaps of up to 0.66 messages.
CALIBRATION_STEPS = 12
HELD_OUT_SEEDS = range(2000, 2500)
# Layouts for the heuristic and learned experiments. The pilot keeps
# pilot.LAYOUTS, so adding a layout here leaves pilot-results.json unchanged.
# Forced Coordination splits the kitchen, so its agents pass items over a
# counter (see Controller.handoffs). On Asymmetric Advantages and Cramped
# Corridor, sending lowers reward, which leaves room for a gate that learns
# to stay silent.
EXPERIMENT_LAYOUTS = LAYOUTS + (
    "forced_coordination",
    "asymmetric_advantages",
    "cramped_corridor",
)
# Custom kitchen (layouts/two_recipe.layout) with onion and tomato orders,
# where an agent's held item does not reveal which pot it will fill. Kept
# out of EXPERIMENT_LAYOUTS so the committed results for those layouts stay
# unchanged.
TWO_RECIPE_EXPERIMENT_LAYOUTS = TWO_RECIPE_LAYOUTS
# Layout sets selectable with --layout-set. "standard" reproduces the
# committed heuristic and learned results.
LAYOUT_SETS = {
    "standard": EXPERIMENT_LAYOUTS,
    "two_recipe": TWO_RECIPE_EXPERIMENT_LAYOUTS,
}
# Cost sweep comparing the benefit of communication where intent is hidden
# (two-recipe kitchen) and where it can be inferred (its one-recipe
# control). Both use the primary script and per-seed start tiles.
KITCHEN_SWEEP_LAYOUTS = CONTROL_LAYOUTS + TWO_RECIPE_LAYOUTS
# Per-episode counts added to the kitchen sweep where a kitchen reports them.
RECIPE_COUNTS = ("ruined_soups", "wasted_ingredients")
BOOTSTRAP_RESAMPLES = 2000
# Go/no-go check for the two-recipe kitchen, under every script setting:
# (a) always-send beats silence by at least one soup of IQM team reward, with
# a paired bootstrap 95% interval that excludes zero, and (b) sending only
# after the opening (see opening_gate) keeps at least half of that gain, with
# an interval that excludes zero, so the gain does not come from the opening
# alone.
GO_MIN_IQM_GAIN = 20
GO_MIN_LATE_SHARE = 0.5
# Script settings for the go/no-go check: the original controller and the one
# with both freeze fixes (see controller_variants.py), which is the primary
# script for the custom kitchens (pilot.PRIMARY_SCRIPT). Both are explicit,
# because make_controller gives custom kitchens the primary script.
SCRIPT_SETTINGS = {
    "default": {"set_down": False, "fetch_limit": False},
    "set_down_fetch_limit": {"set_down": True, "fetch_limit": True},
}
# Diagnostic gates for the two-recipe kitchen send every tick before or from
# this tick, to separate the opening race for the first pot from later play.
OPENING_TICKS = 10
# Per-episode counts summarized in the two-recipe experiment. completed_orders
# counts only paid deliveries, so it is the headline count there.
TWO_RECIPE_METRICS = (
    "team_return",
    "completed_orders",
    "ruined_soups",
    "wasted_ingredients",
    "messages_sent",
    "blocked_moves",
    "duplicate_commitments",
)
# Hidden-intent check in both custom kitchens. Every condition uses
# private_choice, so the intent is hidden, and the primary script. Blind
# silent plans as if the teammate were absent; every other condition
# watches the teammate (observe) and a message replaces the prediction. GO
# needs (a) always-send to beat watching by at least one soup of IQM team
# reward in the two-recipe kitchen, with an interval that excludes zero, and
# (b) that gain to exceed the one-recipe gain: a difference-in-differences
# above zero whose interval excludes zero (see difference_in_differences).
HIDDEN_INTENT_CONDITIONS = {
    "blind_silent": (False, silent),
    "watching": (True, silent),
    "always_send": (True, always_send),
    "conflict_rule": (True, conflict_rule),
}
# Reference without private choices: the nearest-task script, where the
# teammate's intent is inferable from the visible state.
PUBLIC_CHOICE_CONDITIONS = ("blind_silent", "watching", "always_send")
HIDDEN_INTENT_METRICS = TWO_RECIPE_METRICS + ("predictions", "wrong_predictions")

# Observability check in both custom kitchens with the public nearest-task
# script (no private choices) and the primary script. The watcher's
# observe_level, from most to least seen, with view_range for "view". The
# view range was chosen on calibration seeds 100-199: at range 1 the watcher
# misses 80% of conflicts in the two-recipe kitchen, the only range at which
# it misses at least half; from range 2 on it misses at most 22% and plays
# like the full watcher. Ordered by the calibration miss rate at conflict
# ticks (full 0%, hidden_item 57%, view_1 80%, blind 100%).
OBSERVABILITY_LEVELS = {
    "full": ("full", None),
    "hidden_item": ("hidden_item", None),
    "view_1": ("view", 1),
    "blind": ("blind", None),
}
# The most limited level that still predicts, for GO criterion (b).
MOST_LIMITED_LEVEL = "view_1"
# GO (b): at full, always-send minus watching must have an interval that
# includes zero or an IQM within this many points of zero.
FEW_POINTS = 5
OBSERVABILITY_METRICS = HIDDEN_INTENT_METRICS + (
    "conflict_ticks",
    "missed_conflicts",
    "conflict_wrong_predictions",
)

# Paired adjusted-reward comparisons reported at every message cost.
SWEEP_COMPARISONS = (
    ("learned", "silent"),
    ("learned", "always_send"),
    ("learned", "conflict_rule"),
    ("learned", "random_matched_to_learned"),
    ("learned_linear", "silent"),
    ("learned_linear", "always_send"),
    ("learned_linear", "conflict_rule"),
    ("learned_linear", "random_matched_to_learned_linear"),
    ("learned_linear", "learned"),
    ("conflict_rule", "silent"),
    ("conflict_rule", "always_send"),
    ("conflict_rule", "random_matched"),
    ("always_send", "silent"),
)
# Per-episode counts summarized and compared at every message cost, with the
# same pairs as SWEEP_COMPARISONS.
COORDINATION_METRICS = ("completed_orders", "blocked_moves", "duplicate_commitments")


def iqm(values):
    """Interquartile mean: the mean after trimming 25% from each end.

    Matches scipy.stats.trim_mean(values, 0.25), which the rliable library
    uses: floor(n / 4) values are dropped from each end.
    """
    ordered = sorted(values)
    cut = len(ordered) // 4
    return mean(ordered[cut : len(ordered) - cut])


def percentile_interval(resamples):
    """Return the 2.5th and 97.5th percentiles of bootstrap resamples."""
    ordered = sorted(resamples)
    count = len(ordered)
    return [ordered[round(0.025 * count)], ordered[round(0.975 * count) - 1]]


def bootstrap_seeds(seeds, statistic):
    """Percentile bootstrap over seeds. ``statistic`` maps a seed list to a float."""
    rng = Random(0)
    return percentile_interval(
        [statistic(rng.choices(seeds, k=len(seeds))) for _ in range(BOOTSTRAP_RESAMPLES)]
    )


def summarize(values_by_seed):
    """IQM and mean over seeds, with a bootstrap 95% interval for the IQM."""
    seeds = sorted(values_by_seed)
    return {
        "iqm": iqm(values_by_seed.values()),
        "iqm_95_percent_interval": bootstrap_seeds(
            seeds, lambda sample: iqm(values_by_seed[seed] for seed in sample)
        ),
        "mean": mean(values_by_seed.values()),
    }


def adjusted_returns(condition, cost):
    """Per-seed team reward minus the message cost times messages sent."""
    return {
        episode["seed"]: episode["team_return"] - cost * episode["messages_sent"]
        for episode in condition["episodes"]
    }


def random_policy(rate, seed, repeat, *, eligible_only=False):
    """Send with probability ``rate`` per tick, or per eligible tick.

    With ``eligible_only``, only ticks where the learned gate could act count
    as opportunities. That gives a random baseline with the same eligibility
    as the learned gate.
    """
    # Draw independently of the simulator RNG so each condition shares setup
    # and collision recovery draws with its paired scenarios.
    rng = Random(f"random-send:{seed}:{repeat}")

    def send(controller, state, sender, intent):
        # The draw comes first and happens every tick, so the random stream
        # does not depend on which ticks are eligible.
        return rng.random() < rate and (
            not eligible_only or send_features(controller, state, sender, intent) is not None
        )

    return send


def eligible_random_policy(rate):
    """Policy factory for a random gate limited to learned-gate opportunities."""

    def make_policy(seed, repeat):
        return random_policy(rate, seed, repeat, eligible_only=True)

    return make_policy


def evaluate(controller, seeds, make_policy, repeats=1):
    """Run a condition on each seed and summarize its metrics.

    ``make_policy(seed, repeat)`` builds a fresh send policy for each run.
    With several repeats, each seed's metrics are averaged first, so every
    seed counts once in the summaries and in paired comparisons.
    """
    episodes = []
    for seed in seeds:
        trials = []
        for repeat in range(repeats):
            metrics, _ = run_episode(controller, seed, make_policy(seed, repeat))
            trials.append(asdict(metrics))
        episode = {
            metric: mean(trial[metric] for trial in trials) for metric in trials[0]
        }
        episodes.append({"seed": seed, **episode})
    return {
        "means": {
            metric: mean(episode[metric] for episode in episodes) for metric in trials[0]
        },
        "iqms": {metric: iqm(episode[metric] for episode in episodes) for metric in trials[0]},
        "episodes": episodes,
    }


def metric_by_seed(condition, metric):
    """Per-seed values of one episode metric, such as blocked moves."""
    return {episode["seed"]: episode[metric] for episode in condition["episodes"]}


def require_one_episode_per_seed(*conditions):
    """Reject conditions that repeat a seed, which per-seed dicts would hide."""
    for condition in conditions:
        seeds = [episode["seed"] for episode in condition["episodes"]]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Paired comparisons require one episode per seed per condition")


def compare_rewards(policy, reference, message_cost=0):
    """Compare communication-adjusted reward between two conditions, paired by seed."""
    require_one_episode_per_seed(policy, reference)
    return compare_paired(
        adjusted_returns(policy, message_cost), adjusted_returns(reference, message_cost)
    )


def compare_metric(policy, reference, metric):
    """Compare an episode metric between two conditions, paired by seed."""
    require_one_episode_per_seed(policy, reference)
    return compare_paired(metric_by_seed(policy, metric), metric_by_seed(reference, metric))


def compare_paired(trial, baseline):
    """Compare two conditions' per-seed values, ``trial`` minus ``baseline``.

    The headline statistic is the difference in IQM between the two
    conditions. Each bootstrap resample draws seeds with replacement and uses
    the same seeds for both conditions, so the interval keeps the pairing.
    The mean of the per-seed differences is kept for comparison.
    """
    if not trial or trial.keys() != baseline.keys():
        raise ValueError("Paired comparisons require the same nonempty set of seeds")

    def iqm_difference(sample):
        return iqm(trial[seed] for seed in sample) - iqm(baseline[seed] for seed in sample)

    seeds = sorted(trial)
    deltas = [trial[seed] - baseline[seed] for seed in seeds]
    return {
        "iqm_difference": iqm_difference(seeds),
        "iqm_difference_95_percent_interval": bootstrap_seeds(seeds, iqm_difference),
        "mean_difference": mean(deltas),
        "mean_difference_95_percent_interval": bootstrap_seeds(
            list(range(len(deltas))), lambda sample: mean(deltas[i] for i in sample)
        ),
    }


def evaluate_baselines(controller, seeds, calibration_seeds=CALIBRATION_SEEDS):
    """Evaluate the fixed gates, plus a random gate matched to the heuristic.

    The random gate's per-tick rate is the heuristic's mean messages per tick
    on the calibration seeds, so the two spend about the same budget.
    """
    calibration = evaluate(controller, calibration_seeds, lambda *_: conflict_rule)
    rate = calibration["means"]["messages_sent"] / HORIZON
    return rate, {
        "silent": evaluate(controller, seeds, lambda *_: silent),
        "always_send": evaluate(controller, seeds, lambda *_: always_send),
        "conflict_rule": evaluate(controller, seeds, lambda *_: conflict_rule),
        "random_matched": evaluate(
            controller,
            seeds,
            lambda seed, repeat: random_policy(rate, seed, repeat),
            repeats=RANDOM_REPEATS,
        ),
    }


def match_message_budget(messages_at_rate, target):
    """Find a per-opportunity rate whose calibration volume is close to a target.

    Bisects on the rate, assuming messages rise with the rate. Returns the
    tried rate whose message count was closest to ``target``, along with that
    count. ``messages_at_rate`` is cached by the caller, so repeated rates
    cost nothing.
    """
    if target == 0:
        return 0.0, 0.0
    lower, upper = 0.0, 1.0
    full_count = messages_at_rate(upper)
    if full_count == target:
        return upper, full_count
    candidates = [(lower, 0.0), (upper, full_count)]
    for _ in range(CALIBRATION_STEPS):
        rate = (lower + upper) / 2
        message_count = messages_at_rate(rate)
        candidates.append((rate, message_count))
        if message_count == target:
            break
        if message_count < target:
            lower = rate
        else:
            upper = rate
    return min(candidates, key=lambda candidate: abs(candidate[1] - target))


def run_heuristic(layouts=EXPERIMENT_LAYOUTS):
    """Compare the heuristic gate with its matched random gate on the pilot seeds."""
    results = {
        "horizon": HORIZON,
        "evaluation_seeds": list(range(SCENARIOS)),
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "random_repeats_per_seed": RANDOM_REPEATS,
        "layouts": {},
    }
    for layout in layouts:
        controller = make_controller(layout)
        rate, conditions = evaluate_baselines(controller, range(SCENARIOS))
        rule = conditions["conflict_rule"]
        full = conditions["always_send"]
        results["layouts"][layout] = {
            "calibrated_random_rate": rate,
            "conditions": conditions,
            "always_send_reward_retained": (
                rule["means"]["team_return"] / full["means"]["team_return"]
            ),
            "team_return": {
                name: summarize(adjusted_returns(condition, 0))
                for name, condition in conditions.items()
            },
            "rule_vs_random_reward": compare_rewards(rule, conditions["random_matched"]),
        }
    return results


# Named checks reported for every layout of the learned experiment.
# Held-out message counts of the learned gate and its matched random gate
# should agree within this fraction of the learned gate's count.
MESSAGE_BUDGET_TOLERANCE = 0.05


def learned_checks(sweep, gate="learned", random="random_matched_to_learned"):
    """Sanity checks on one layout's cost sweep for the ``gate`` condition.

    At cost 0 sending is free, so the learned gate can do anything the
    heuristic does and should not trail it. The matched random gate is only
    a fair comparison when it sends about as many messages as the learned
    gate on the held-out seeds, not just on the calibration seeds.
    """
    checks = {}
    free = [row for row in sweep if row["message_cost"] == 0]
    if free:
        comparison = free[0]["comparisons"][f"{gate}_vs_conflict_rule"]
        checks[f"cost_zero_{gate}_minus_conflict_rule"] = {
            "iqm_difference": comparison["iqm_difference"],
            "iqm_difference_95_percent_interval": comparison[
                "iqm_difference_95_percent_interval"
            ],
            "passes": comparison["iqm_difference"] >= 0,
        }
    budgets = []
    for row in sweep:
        learned = row[gate]["means"]["messages_sent"]
        matched = row[random]["means"]["messages_sent"]
        gap = abs(matched - learned) / learned if learned else float(matched != 0)
        budgets.append(
            {
                "message_cost": row["message_cost"],
                "learned_messages": learned,
                "random_messages": matched,
                "relative_gap": gap,
                "passes": gap <= MESSAGE_BUDGET_TOLERANCE,
            }
        )
    suffix = "" if gate == "learned" else f"_{gate}"
    checks[f"held_out_message_budget{suffix}"] = budgets
    return checks


def run_learned(costs=DEFAULT_COSTS, workers=1, layouts=EXPERIMENT_LAYOUTS):
    """Fit the learned gate at each cost and score every condition on held-out seeds.

    For each layout: collect paired training transitions once, evaluate the
    fixed baselines once, then for each cost fit a policy, match a random gate
    to its message budget on the calibration seeds, and compare all
    conditions on the held-out seeds. Layouts are independent and every
    random draw is seeded, so ``workers`` processes give identical results.
    """
    results = {
        "horizon": HORIZON,
        "training_seeds": list(TRAINING_SEEDS),
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "probes_per_training_episode": PROBES_PER_EPISODE,
        "training_exploration_rates": EXPLORATION_RATES,
        "training_time_bin_width": TIME_BIN_WIDTH,
        "random_repeats_per_seed": RANDOM_REPEATS,
        "random_matched_to_learned_eligibility": "same_as_learned",
        "layouts": {},
    }
    jobs = [(layout, tuple(costs)) for layout in layouts]
    if workers > 1:
        with Pool(workers) as pool:
            results_by_layout = pool.starmap(learned_layout, jobs)
    else:
        results_by_layout = [learned_layout(*job) for job in jobs]
    for layout, result in zip(layouts, results_by_layout):
        results["layouts"][layout] = result
        for name, check in result["checks"].items():
            failed = check if isinstance(check, list) else [check]
            if not all(entry["passes"] for entry in failed):
                print(f"check failed: {layout} {name}", file=sys.stderr)
    return results


def calibrated_message_counts(controller):
    """Mean calibration messages of the eligible random gate at a rate, cached.

    Bisection revisits rates across costs, so one cache per layout saves
    work. Every rate's count is seeded, so the cache never changes results.
    """

    @cache
    def messages_at_rate(rate):
        return evaluate(
            controller,
            CALIBRATION_SEEDS,
            eligible_random_policy(rate),
            repeats=RANDOM_REPEATS,
        )["means"]["messages_sent"]

    return messages_at_rate


def comparison_pairs(conditions):
    """The SWEEP_COMPARISONS pairs whose conditions are both in ``conditions``."""
    return [
        (policy, reference)
        for policy, reference in SWEEP_COMPARISONS
        if policy in conditions and reference in conditions
    ]


def gate_and_matched_random(controller, policy, messages_at_rate):
    """Score a fitted gate and a random gate matched to its message budget.

    The random gate's rate comes from its message counts on the calibration
    seeds, so nothing about it is tuned on the held-out seeds. Its target is
    the fitted gate's mean messages on the held-out seeds: a fitted gate can
    send more or fewer messages there than on the calibration seeds, and
    matching the calibration count then leaves the two budgets apart. Only
    the gate's message count is used, never its reward or orders.
    """
    gate = evaluate(controller, HELD_OUT_SEEDS, lambda *_: policy)
    target_messages = gate["means"]["messages_sent"]
    rate, matched_messages = match_message_budget(messages_at_rate, target_messages)
    random_matched = evaluate(
        controller,
        HELD_OUT_SEEDS,
        eligible_random_policy(rate),
        repeats=RANDOM_REPEATS,
    )
    return gate, random_matched, rate, target_messages, matched_messages


def learned_cost_row(controller, probes, baselines, cost, messages_at_rate, linear=True):
    """One row of the cost sweep: fit, budget-match, evaluate and compare.

    With ``linear``, the approximate Q-learning gate (Gate E) is fitted on the
    same probes and scored the same way. It acts at the same eligible
    conflicts, so it uses the same random-gate eligibility.
    """
    policy = fit_send_policy(probes, cost)
    learned, random_matched, rate, target_messages, matched_messages = (
        gate_and_matched_random(controller, policy, messages_at_rate)
    )
    conditions = {
        **baselines,
        "learned": learned,
        "random_matched_to_learned": random_matched,
    }
    row = {
        "message_cost": cost,
        "fit": policy.fit_stats,
        "calibrated_random_rate": rate,
        "held_out_learned_messages": target_messages,
        "calibration_random_messages": matched_messages,
        "learned": learned,
        "random_matched_to_learned": random_matched,
    }
    if linear:
        gate_e = fit_linear_send_policy(probes, cost, linear_input_names(controller))
        (
            learned_linear,
            random_matched_linear,
            linear_rate,
            linear_target_messages,
            linear_matched_messages,
        ) = gate_and_matched_random(controller, gate_e, messages_at_rate)
        conditions["learned_linear"] = learned_linear
        conditions["random_matched_to_learned_linear"] = random_matched_linear
        row.update(
            {
                "fit_linear": gate_e.fit_stats,
                "linear_weights": gate_e.weights,
                "calibrated_random_rate_linear": linear_rate,
                "held_out_learned_linear_messages": linear_target_messages,
                "calibration_random_linear_messages": linear_matched_messages,
                "learned_linear": learned_linear,
                "random_matched_to_learned_linear": random_matched_linear,
            }
        )
    pairs = comparison_pairs(conditions)
    row.update(
        {
            # All conditions share the held-out seeds, so every row
            # of the sweep compares them on the same episodes.
            "adjusted_return": {
                name: summarize(adjusted_returns(condition, cost))
                for name, condition in conditions.items()
            },
            "comparisons": {
                f"{policy}_vs_{reference}": compare_rewards(
                    conditions[policy], conditions[reference], cost
                )
                for policy, reference in pairs
            },
            # Coordination counts do not depend on the message cost,
            # but the learned and matched random gates change with it.
            "coordination": {
                metric: {
                    "summaries": {
                        name: summarize(metric_by_seed(condition, metric))
                        for name, condition in conditions.items()
                    },
                    "comparisons": {
                        f"{policy}_vs_{reference}": compare_metric(
                            conditions[policy], conditions[reference], metric
                        )
                        for policy, reference in pairs
                    },
                }
                for metric in COORDINATION_METRICS
            },
        }
    )
    return row


def learned_layout_result(probes, baseline_rate, baselines, sweep, linear=True):
    """Assemble one layout's learned-experiment entry from its parts."""
    checks = learned_checks(sweep)
    if linear:
        checks.update(
            learned_checks(sweep, "learned_linear", "random_matched_to_learned_linear")
        )
    return {
        "training_probes": sum(len(samples) for samples in probes.values()),
        "conflict_rule_random_rate": baseline_rate,
        "baselines": baselines,
        "cost_sweep": sweep,
        "checks": checks,
    }


def learned_layout(layout, costs):
    """Run the learned experiment on one layout. See run_learned."""
    controller = make_controller(layout)
    probes = collect_send_probes(controller)
    baseline_rate, baselines = evaluate_baselines(controller, HELD_OUT_SEEDS)
    messages_at_rate = calibrated_message_counts(controller)
    sweep = [
        learned_cost_row(controller, probes, baselines, cost, messages_at_rate)
        for cost in costs
    ]
    return learned_layout_result(probes, baseline_rate, baselines, sweep)


# This worker process's (layout, controller). Building a kitchen rewrites the
# simulator's class-level recipe settings, so a switch of layout rebuilds.
_worker_kitchen = None


def kitchen_controller(layout):
    """Controller for ``layout`` in this process, rebuilt when the layout changes."""
    global _worker_kitchen
    if _worker_kitchen is None or _worker_kitchen[0] != layout:
        _worker_kitchen = (layout, make_controller(layout))
    return _worker_kitchen[1]


def _rollout_job(layout, seed, rate, override):
    return rollout(kitchen_controller(layout), seed, rate, override)


def _baselines_job(layout):
    return evaluate_baselines(kitchen_controller(layout), HELD_OUT_SEEDS)


def _cost_job(layout, probes, baselines, cost):
    controller = kitchen_controller(layout)
    return learned_cost_row(
        controller, probes, baselines, cost, calibrated_message_counts(controller)
    )


def recipe_counts(conditions):
    """Summaries and paired comparisons of RECIPE_COUNTS, for kitchens that report them."""
    episode = conditions["silent"]["episodes"][0]
    return {
        metric: {
            "summaries": {
                name: summarize(metric_by_seed(condition, metric))
                for name, condition in conditions.items()
            },
            "comparisons": {
                f"{policy}_vs_{reference}": compare_metric(
                    conditions[policy], conditions[reference], metric
                )
                for policy, reference in comparison_pairs(conditions)
            },
        }
        for metric in RECIPE_COUNTS
        if metric in episode
    }


def run_kitchen_sweep(costs=DEFAULT_COSTS, workers=1, layouts=KITCHEN_SWEEP_LAYOUTS):
    """The learned experiment on the custom kitchens, spread over ``workers``.

    Gives each layout the same entry learned_layout would, plus RECIPE_COUNTS
    where the kitchen reports them. Training rollouts run in parallel, the
    fixed baselines alongside them, and then every (layout, cost) row is its
    own job. Every random draw is seeded, so ``workers`` never changes the
    results. Gate E (the linear gate) is fit beside gate D, with the inputs
    linear_input_names gives each kitchen.
    """
    results = {
        "horizon": HORIZON,
        "training_seeds": list(TRAINING_SEEDS),
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "probes_per_training_episode": PROBES_PER_EPISODE,
        "training_exploration_rates": EXPLORATION_RATES,
        "training_time_bin_width": TIME_BIN_WIDTH,
        "random_repeats_per_seed": RANDOM_REPEATS,
        "random_matched_to_learned_eligibility": "same_as_learned",
        "controller_options": PRIMARY_SCRIPT,
        "layouts": {},
    }
    with Pool(workers) as pool:
        pending = {
            layout: pool.apply_async(_baselines_job, (layout,)) for layout in layouts
        }
        probes = {}
        for layout in layouts:

            def run_rollouts(jobs, layout=layout):
                return pool.starmap(
                    _rollout_job, [(layout, *job) for job in jobs], chunksize=8
                )

            probes[layout] = collect_send_probes(None, run_rollouts)
        baselines = {layout: job.get() for layout, job in pending.items()}
        jobs = [(layout, cost) for layout in layouts for cost in costs]
        rows = pool.starmap(
            _cost_job,
            [(layout, probes[layout], baselines[layout][1], cost) for layout, cost in jobs],
            chunksize=1,
        )
    for layout in layouts:
        baseline_rate, conditions = baselines[layout]
        sweep = [row for (name, _), row in zip(jobs, rows) if name == layout]
        for row in sweep:
            row["recipe_counts"] = recipe_counts(
                {
                    **conditions,
                    "learned": row["learned"],
                    "random_matched_to_learned": row["random_matched_to_learned"],
                    "learned_linear": row["learned_linear"],
                    "random_matched_to_learned_linear": row[
                        "random_matched_to_learned_linear"
                    ],
                }
            )
        results["layouts"][layout] = learned_layout_result(
            probes[layout], baseline_rate, conditions, sweep
        )
    return results


def opening_gate(ticks=OPENING_TICKS, *, opening=True):
    """Always-send during the first ``ticks`` ticks only, or only after them."""

    def send(controller, state, sender, intent):
        return (state.timestep < ticks) == opening

    return send


def excludes_zero(comparison):
    """True when a paired comparison's IQM interval lies entirely on one side of zero."""
    low, high = comparison["iqm_difference_95_percent_interval"]
    return low > 0 or high < 0


def go_decision(always, late, threshold=GO_MIN_IQM_GAIN, late_share=GO_MIN_LATE_SHARE):
    """Apply the two-recipe GO criteria to paired team-reward comparisons.

    ``always`` is always-send minus silent and ``late`` is the after-opening
    gate minus silent. GO needs (a) an always-send gain of at least
    ``threshold`` whose interval excludes zero, and (b) a late gain of at
    least ``late_share`` of the always-send gain whose interval excludes zero.
    """
    gain = always["iqm_difference"]
    return (
        gain >= threshold
        and excludes_zero(always)
        and late["iqm_difference"] >= late_share * gain
        and excludes_zero(late)
    )


def difference_in_differences(trial_a, base_a, trial_b, base_b):
    """(trial - base in kitchen A) minus (trial - base in kitchen B).

    Each kitchen's difference is paired by seed, as in compare_paired. The
    two kitchens are bootstrapped independently: every resample draws seeds
    with replacement for kitchen A from Random(0), the stream compare_paired
    uses, and separately for kitchen B from Random(1), computes each
    kitchen's paired difference on its own resample, and subtracts. The
    interval is the percentile interval of those resampled
    differences-in-differences. Reported for the IQM difference (headline)
    and the mean difference.
    """
    for trial, base in ((trial_a, base_a), (trial_b, base_b)):
        if not trial or trial.keys() != base.keys():
            raise ValueError("Paired comparisons require the same nonempty set of seeds")

    def iqm_difference(trial, base, sample):
        return iqm(trial[seed] for seed in sample) - iqm(base[seed] for seed in sample)

    def mean_difference(trial, base, sample):
        return mean(trial[seed] - base[seed] for seed in sample)

    seeds_a, seeds_b = sorted(trial_a), sorted(trial_b)
    rng_a, rng_b = Random(0), Random(1)
    resamples = [
        (rng_a.choices(seeds_a, k=len(seeds_a)), rng_b.choices(seeds_b, k=len(seeds_b)))
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    result = {}
    for name, statistic in (("iqm", iqm_difference), ("mean", mean_difference)):
        result[f"{name}_difference_in_differences"] = statistic(
            trial_a, base_a, seeds_a
        ) - statistic(trial_b, base_b, seeds_b)
        result[f"{name}_difference_in_differences_95_percent_interval"] = (
            percentile_interval(
                [
                    statistic(trial_a, base_a, sample_a)
                    - statistic(trial_b, base_b, sample_b)
                    for sample_a, sample_b in resamples
                ]
            )
        )
    return result


def hidden_intent_go(gain, did, threshold=GO_MIN_IQM_GAIN):
    """Apply the hidden-intent GO criteria.

    ``gain`` is always-send minus watching in the two-recipe kitchen, from
    compare_paired, and ``did`` the difference-in-differences against the
    one-recipe kitchen. GO needs (a) a gain of at least ``threshold`` whose
    interval excludes zero and (b) a difference-in-differences above zero
    whose interval lies above zero.
    """
    low, _ = did["iqm_difference_in_differences_95_percent_interval"]
    return (
        gain["iqm_difference"] >= threshold
        and excludes_zero(gain)
        and did["iqm_difference_in_differences"] > 0
        and low > 0
    )


def hidden_intent_kitchen(layout, conditions, private_choice):
    """Run the named hidden-intent conditions on the held-out seeds."""
    results = {}
    for name in conditions:
        observe, gate = HIDDEN_INTENT_CONDITIONS[name]
        controller = make_controller(
            layout, observe=observe, private_choice=private_choice
        )
        results[name] = evaluate(controller, HELD_OUT_SEEDS, lambda *_, gate=gate: gate)
    return results


def prediction_error_rate(condition):
    """Share of watching predictions that differed from the actual intent."""
    predictions = sum(episode.get("predictions", 0) for episode in condition["episodes"])
    if not predictions:
        return None
    return sum(episode["wrong_predictions"] for episode in condition["episodes"]) / predictions


def kitchen_metric(condition, metric):
    """Per-seed values of a metric, 0 where the condition does not report it.

    A blind controller without private choices in the one-recipe kitchen
    keeps the original Metrics, which have no ruined soups or predictions.
    """
    require_one_episode_per_seed(condition)
    return {episode["seed"]: episode.get(metric, 0) for episode in condition["episodes"]}


def hidden_intent_summary(conditions, comparisons):
    """Summaries, paired comparisons and prediction error rates for one kitchen."""
    return {
        "summaries": {
            metric: {
                label: summarize(kitchen_metric(condition, metric))
                for label, condition in conditions.items()
            }
            for metric in HIDDEN_INTENT_METRICS
        },
        "comparisons": {
            f"{trial}_vs_{base}": {
                metric: compare_paired(
                    kitchen_metric(conditions[trial], metric),
                    kitchen_metric(conditions[base], metric),
                )
                for metric in HIDDEN_INTENT_METRICS
            }
            for trial, base in comparisons
        },
        "prediction_error_rate": {
            label: prediction_error_rate(condition)
            for label, condition in conditions.items()
        },
    }


def run_hidden_intent():
    """Go/no-go check: does announcing a hidden intent beat watching?

    Runs every HIDDEN_INTENT_CONDITIONS condition with private choices in
    both custom kitchens on the held-out seeds, plus the
    PUBLIC_CHOICE_CONDITIONS reference without private choices. The primary
    comparison is always-send minus watching. Gate D and gate E are not run.
    """
    comparisons = (
        ("watching", "blind_silent"),
        ("always_send", "watching"),
        ("conflict_rule", "watching"),
        ("always_send", "blind_silent"),
    )
    results = {
        "horizon": HORIZON,
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "go_min_iqm_gain": GO_MIN_IQM_GAIN,
        "controller_options": PRIMARY_SCRIPT,
        "layouts": {},
    }
    returns = {}
    for layout in KITCHEN_SWEEP_LAYOUTS:
        hidden = hidden_intent_kitchen(layout, HIDDEN_INTENT_CONDITIONS, True)
        public = hidden_intent_kitchen(layout, PUBLIC_CHOICE_CONDITIONS, False)
        returns[layout] = {
            label: metric_by_seed(hidden[label], "team_return")
            for label in ("always_send", "watching")
        }
        results["layouts"][layout] = {
            "private_choice": {
                **hidden_intent_summary(hidden, comparisons),
                "conditions": hidden,
            },
            "public_choice": {
                **hidden_intent_summary(public, comparisons[:2] + comparisons[3:]),
                "conditions": public,
            },
        }
    (two,), (one,) = TWO_RECIPE_LAYOUTS, CONTROL_LAYOUTS
    did = difference_in_differences(
        returns[two]["always_send"], returns[two]["watching"],
        returns[one]["always_send"], returns[one]["watching"],
    )
    gain = results["layouts"][two]["private_choice"]["comparisons"][
        "always_send_vs_watching"
    ]["team_return"]
    results["difference_in_differences"] = did
    results["go"] = hidden_intent_go(gain, did)
    return results


def paired_gain_change(trial_a, base_a, trial_b, base_b):
    """(trial_a - base_a) - (trial_b - base_b) on the same seeds.

    All four conditions ran on the same seeds, so each bootstrap resample
    draws seeds with replacement once, from Random(0) as in compare_paired,
    and uses them for every condition. Reported for the IQM differences
    (headline) and the mean per-seed differences.
    """
    conditions = (trial_a, base_a, trial_b, base_b)
    if not trial_a or any(condition.keys() != trial_a.keys() for condition in conditions):
        raise ValueError("Paired comparisons require the same nonempty set of seeds")

    def iqm_change(sample):
        return (
            iqm(trial_a[seed] for seed in sample) - iqm(base_a[seed] for seed in sample)
        ) - (iqm(trial_b[seed] for seed in sample) - iqm(base_b[seed] for seed in sample))

    def mean_change(sample):
        return mean(
            (trial_a[seed] - base_a[seed]) - (trial_b[seed] - base_b[seed])
            for seed in sample
        )

    seeds = sorted(trial_a)
    return {
        "iqm_change": iqm_change(seeds),
        "iqm_change_95_percent_interval": bootstrap_seeds(seeds, iqm_change),
        "mean_change": mean_change(seeds),
        "mean_change_95_percent_interval": bootstrap_seeds(seeds, mean_change),
    }


def missed_conflict_rate(condition, seeds=None):
    """Share of conflict ticks the watcher missed, pooled over episodes."""
    episodes = condition["episodes"]
    if seeds is not None:
        by_seed = {episode["seed"]: episode for episode in episodes}
        episodes = [by_seed[seed] for seed in seeds]
    ticks = sum(episode["conflict_ticks"] for episode in episodes)
    return sum(episode["missed_conflicts"] for episode in episodes) / ticks if ticks else None


def missed_conflict_change(limited, full):
    """Increase in the pooled missed-conflict rate from ``full`` to ``limited``.

    The interval resamples seeds with replacement from Random(0) and pools
    each condition's conflict ticks over the resampled seeds.
    """
    require_one_episode_per_seed(limited, full)
    seeds = sorted(episode["seed"] for episode in full["episodes"])

    def change(sample):
        return missed_conflict_rate(limited, sample) - missed_conflict_rate(full, sample)

    return {
        "rate_change": change(seeds),
        "rate_change_95_percent_interval": bootstrap_seeds(seeds, change),
    }


def observability_go(manipulation, gains, most_limited=MOST_LIMITED_LEVEL, threshold=GO_MIN_IQM_GAIN):
    """Apply the observability GO criteria in the two-recipe kitchen.

    ``manipulation`` maps each limited level to missed_conflict_change
    against full, and ``gains`` maps each level to always-send minus
    watching from compare_paired. GO needs (a) a higher missed-conflict rate
    at hidden_item and at the view level than at full; (b) a gain at full
    whose interval includes zero or whose IQM is within FEW_POINTS of zero,
    and a gain at the most limited level that still predicts of at least
    ``threshold`` with an interval that excludes zero.
    """
    full = gains["full"]
    low, high = full["iqm_difference_95_percent_interval"]
    limited = gains[most_limited]
    return (
        all(change["rate_change"] > 0 for change in manipulation.values())
        and (low <= 0 <= high or abs(full["iqm_difference"]) <= FEW_POINTS)
        and limited["iqm_difference"] >= threshold
        and excludes_zero(limited)
    )


def run_observability():
    """Go/no-go check: does always-send beat watching once watching sees less?

    Runs watching (silent) and the heuristic at every OBSERVABILITY_LEVELS
    level, and always-send once (a message every tick replaces any
    prediction, so the level does not matter), in both custom kitchens on
    the held-out seeds, with the public script. Reports always-send and the
    heuristic minus watching at each level, the missed-conflict rate, and
    the trend from full to the most limited level. GO is decided in the
    two-recipe kitchen; the one-recipe kitchen is a secondary reference.
    Neither gate D nor gate E is refit.
    """
    results = {
        "horizon": HORIZON,
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "go_min_iqm_gain": GO_MIN_IQM_GAIN,
        "few_points": FEW_POINTS,
        "controller_options": PRIMARY_SCRIPT,
        "levels": {
            label: {"observe_level": level, "view_range": view_range}
            for label, (level, view_range) in OBSERVABILITY_LEVELS.items()
        },
        "most_limited_level": MOST_LIMITED_LEVEL,
        "layouts": {},
    }
    for layout in KITCHEN_SWEEP_LAYOUTS:
        conditions = {}
        for label, (level, view_range) in OBSERVABILITY_LEVELS.items():
            controller = make_controller(
                layout, observe=True, observe_level=level, view_range=view_range
            )
            conditions[f"watching_{label}"] = evaluate(
                controller, HELD_OUT_SEEDS, lambda *_: silent
            )
            conditions[f"conflict_rule_{label}"] = evaluate(
                controller, HELD_OUT_SEEDS, lambda *_: conflict_rule
            )
        conditions["always_send"] = evaluate(
            make_controller(layout, observe=True, observe_level="full"),
            HELD_OUT_SEEDS,
            lambda *_: always_send,
        )
        reward = {
            label: metric_by_seed(condition, "team_return")
            for label, condition in conditions.items()
        }
        comparisons = {}
        for label in OBSERVABILITY_LEVELS:
            for trial in ("always_send", f"conflict_rule_{label}"):
                comparisons[f"{trial}_vs_watching_{label}"] = {
                    metric: compare_metric(conditions[trial], conditions[f"watching_{label}"], metric)
                    for metric in OBSERVABILITY_METRICS
                }
        gains = {
            label: comparisons[f"always_send_vs_watching_{label}"]["team_return"]
            for label in OBSERVABILITY_LEVELS
        }
        manipulation = {
            label: missed_conflict_change(conditions[f"watching_{label}"], conditions["watching_full"])
            for label in ("hidden_item", MOST_LIMITED_LEVEL)
        }
        results["layouts"][layout] = {
            "summaries": {
                metric: {
                    label: summarize(metric_by_seed(condition, metric))
                    for label, condition in conditions.items()
                }
                for metric in OBSERVABILITY_METRICS
            },
            "missed_conflict_rate": {
                label: missed_conflict_rate(condition)
                for label, condition in conditions.items()
                if label != "always_send"
            },
            "prediction_error_rate": {
                label: prediction_error_rate(condition)
                for label, condition in conditions.items()
            },
            "manipulation_check": manipulation,
            "comparisons": comparisons,
            # Gain at the most limited predicting level minus the gain at
            # full; with always-send shared, this is watching at full minus
            # watching at that level.
            "trend": {
                label: paired_gain_change(
                    reward["always_send"], reward[f"watching_{label}"],
                    reward["always_send"], reward["watching_full"],
                )
                for label in OBSERVABILITY_LEVELS
                if label != "full"
            },
            "go": observability_go(manipulation, gains),
            "conditions": conditions,
        }
    (two,) = TWO_RECIPE_LAYOUTS
    results["go"] = results["layouts"][two]["go"]
    return results


def run_two_recipe(layouts=TWO_RECIPE_EXPERIMENT_LAYOUTS):
    """Go/no-go check: always-send against silence in the two-recipe kitchen.

    Runs silent, always-send and the heuristic on the held-out seeds under
    each script setting, summarizes every two-recipe metric, and compares
    always-send and the heuristic with silence, paired by seed. Two
    diagnostic gates send every tick only before or only from tick
    OPENING_TICKS. The learned gates (gate D
    and gate E) are not run.
    """
    results = {
        "horizon": HORIZON,
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "go_min_iqm_gain": GO_MIN_IQM_GAIN,
        "go_min_late_share": GO_MIN_LATE_SHARE,
        "opening_ticks": OPENING_TICKS,
        "layouts": {},
    }
    for layout in layouts:
        settings = {}
        for name, options in SCRIPT_SETTINGS.items():
            controller = make_controller(layout, **options)
            conditions = {
                "silent": evaluate(controller, HELD_OUT_SEEDS, lambda *_: silent),
                "always_send": evaluate(controller, HELD_OUT_SEEDS, lambda *_: always_send),
                "conflict_rule": evaluate(
                    controller, HELD_OUT_SEEDS, lambda *_: conflict_rule
                ),
                "opening_only": evaluate(
                    controller, HELD_OUT_SEEDS, lambda *_: opening_gate()
                ),
                "after_opening": evaluate(
                    controller, HELD_OUT_SEEDS, lambda *_: opening_gate(opening=False)
                ),
            }
            comparisons = {
                f"{policy}_vs_silent": {
                    metric: compare_metric(conditions[policy], conditions["silent"], metric)
                    for metric in TWO_RECIPE_METRICS
                }
                for policy in conditions
                if policy != "silent"
            }
            settings[name] = {
                "controller_options": options,
                "summaries": {
                    metric: {
                        label: summarize(metric_by_seed(condition, metric))
                        for label, condition in conditions.items()
                    }
                    for metric in TWO_RECIPE_METRICS
                },
                "comparisons": comparisons,
                "go": go_decision(
                    comparisons["always_send_vs_silent"]["team_return"],
                    comparisons["after_opening_vs_silent"]["team_return"],
                ),
                "conditions": conditions,
            }
        results["layouts"][layout] = {
            "go": all(setting["go"] for setting in settings.values()),
            "script_settings": settings,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=(
            "heuristic", "learned", "two-recipe", "kitchen-sweep", "hidden-intent",
            "observability",
        ),
    )
    parser.add_argument(
        "--layout-set", choices=tuple(LAYOUT_SETS), default="standard",
        help="Layouts to run. The default reproduces the committed results.",
    )
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    parser.add_argument(
        "--costs", type=float, nargs="+", help="Message costs for the learned sweep."
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help=(
            "Processes: one layout each for the learned sweep, shared across rollouts "
            "and cost rows for the kitchen sweep. Results do not change."
        ),
    )
    parser.add_argument(
        "--layouts", nargs="+", choices=EXPERIMENT_LAYOUTS,
        help=(
            "Layouts for the learned sweep, in place of --layout-set. Runs of separate "
            "layouts can be merged."
        ),
    )
    args = parser.parse_args()
    if args.costs is not None and (
        args.experiment not in ("learned", "kitchen-sweep")
        or any(not isfinite(cost) or cost < 0 for cost in args.costs)
    ):
        parser.error("--costs requires the learned experiment and finite nonnegative values")
    layouts = LAYOUT_SETS[args.layout_set]
    if args.experiment == "kitchen-sweep":
        # Always the custom kitchens, whatever --layout-set says.
        results = run_kitchen_sweep(
            DEFAULT_COSTS if args.costs is None else args.costs, workers=args.workers
        )
    elif args.experiment == "observability":
        # Always both custom kitchens, whatever --layout-set says.
        results = run_observability()
    elif args.experiment == "hidden-intent":
        # Always both custom kitchens, whatever --layout-set says.
        results = run_hidden_intent()
    elif args.experiment == "two-recipe":
        # Always the two-recipe kitchen, whatever --layout-set says.
        results = run_two_recipe()
    elif args.experiment == "heuristic":
        results = run_heuristic(layouts)
    else:
        results = run_learned(
            DEFAULT_COSTS if args.costs is None else args.costs,
            workers=args.workers,
            layouts=layouts if args.layouts is None else tuple(args.layouts),
        )
    output = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

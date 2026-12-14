"""Primary test: does each learned gate beat a random gate with the same budget?

The README reports many paired intervals, so a few exclude zero by chance.
This script names one family of primary tests and corrects it for multiple
comparisons. Every other comparison in the README is exploratory.

Primary test, per learned gate, layout and message cost: the paired IQM
difference in adjusted reward between the learned gate and its matched random
gate on the held-out seeds. Both gates send about the same number of messages
at the same eligible conflicts, so a positive difference means the gate picks
better moments to send, not just a better amount. Two-sided bootstrap
p-values come from the same paired resamples as the README's intervals and
are Holm-corrected across the whole family.

The designs built after the check-in (custom kitchens, observation levels,
the recipe gate and 2v2) each get their own family, named by --design. Their
claims are about completed orders, the measure no gate is rewarded on
directly, so their primary test is the paired IQM difference in completed
orders (team A's own orders in 2v2) between each fitted gate and its matched
random gate, at every setting and cost. Each family is Holm-corrected on its
own: each design asks a separate question.

Reads the results files; it does not rerun any episodes.
"""

import argparse
import json
from pathlib import Path
from random import Random

from experiments import BOOTSTRAP_RESAMPLES, adjusted_returns, iqm, percentile_interval

# (gate, matched random gate) pairs. A gate missing from the results, such as
# the linear gate in results from before it existed, is skipped.
PRIMARY_GATES = (
    ("learned", "random_matched_to_learned"),
    ("learned_linear", "random_matched_to_learned_linear"),
)
ALPHA = 0.05
# More resamples than the README intervals use, so the smallest possible
# p-value (2 / P_VALUE_RESAMPLES) stays well below ALPHA after Holm's
# correction across about 40 tests.
P_VALUE_RESAMPLES = 10000


def paired_bootstrap(trial, baseline):
    """IQM difference, its 95% interval and a two-sided bootstrap p-value.

    The interval uses the same seed resamples as experiments.bootstrap_seeds,
    so it equals the one compare_paired reports. The p-value comes from a
    separate, larger set of paired resamples: twice the smaller share on
    either side of zero, with a floor of one resample so it is never 0.
    """
    if not trial or trial.keys() != baseline.keys():
        raise ValueError("Paired comparisons require the same nonempty set of seeds")
    seeds = sorted(trial)

    def difference(sample):
        return iqm(trial[seed] for seed in sample) - iqm(baseline[seed] for seed in sample)

    def resample(seed, count):
        rng = Random(seed)
        return [difference(rng.choices(seeds, k=len(seeds))) for _ in range(count)]

    resamples = resample(0, BOOTSTRAP_RESAMPLES)
    tests = resample(1, P_VALUE_RESAMPLES)
    below = sum(value <= 0 for value in tests)
    above = sum(value >= 0 for value in tests)
    p_value = min(1.0, 2 * max(min(below, above), 1) / len(tests))
    return {
        "iqm_difference": difference(seeds),
        "iqm_difference_95_percent_interval": percentile_interval(resamples),
        "p_value": p_value,
    }


def holm(p_values):
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def learned_tests(results):
    """(labels, gate per seed, random per seed, gate messages, random messages)."""
    for gate, reference in PRIMARY_GATES:
        for layout, layout_results in results["layouts"].items():
            for row in layout_results["cost_sweep"]:
                if gate not in row:
                    continue
                cost = row["message_cost"]
                yield (
                    {"gate": gate, "layout": layout, "message_cost": cost},
                    adjusted_returns(row[gate], cost),
                    adjusted_returns(row[reference], cost),
                    row[gate]["means"]["messages_sent"],
                    row[reference]["means"]["messages_sent"],
                )


def _by_seed(condition, metric):
    return {episode["seed"]: episode[metric] for episode in condition["episodes"]}


def _mean(values):
    return sum(values.values()) / len(values)


def kitchen_tests(results):
    """Completed orders, each fitted gate against its random gate, per kitchen."""
    for gate, reference in PRIMARY_GATES:
        for layout, layout_results in results["layouts"].items():
            for row in layout_results["cost_sweep"]:
                if gate not in row:
                    continue
                yield (
                    {"gate": gate, "layout": layout, "message_cost": row["message_cost"]},
                    _by_seed(row[gate], "completed_orders"),
                    _by_seed(row[reference], "completed_orders"),
                    row[gate]["means"]["messages_sent"],
                    row[reference]["means"]["messages_sent"],
                )


def level_tests(results):
    """Completed orders per observation level, from the rows' per_seed values."""
    for gate, reference in PRIMARY_GATES:
        for level, level_results in results["results"].items():
            for row in level_results["cost_sweep"]:
                per_seed = row["per_seed"]
                if gate not in per_seed:
                    continue
                gate_seeds = _keyed(per_seed[gate])
                random_seeds = _keyed(per_seed[reference])
                yield (
                    {"gate": gate, "layout": level, "message_cost": row["message_cost"]},
                    gate_seeds["completed_orders"],
                    random_seeds["completed_orders"],
                    _mean(gate_seeds["messages_sent"]),
                    _mean(random_seeds["messages_sent"]),
                )


def _keyed(per_seed):
    """per_seed values as {metric: {seed: value}}; JSON turns seed keys into strings."""
    return {
        metric: {int(seed): value for seed, value in values.items()}
        for metric, values in per_seed.items()
    }


def versus_tests(results):
    """Team A's own orders per leak rate, each fitted gate against its random gate."""
    for gate, reference in PRIMARY_GATES:
        for row in results["sweep"]:
            conditions = row["conditions"]
            if gate not in conditions:
                continue
            yield (
                {
                    "gate": gate,
                    "leak_rate": row["leak_rate"],
                    "message_cost": row["message_cost"],
                },
                _by_seed(conditions[gate], "own_orders"),
                _by_seed(conditions[reference], "own_orders"),
                conditions[gate]["means"]["messages_sent"],
                conditions[reference]["means"]["messages_sent"],
            )


# --design: (default results file, metric, test extractor).
DESIGNS = {
    "learned": ("learned-results.json", "adjusted_reward", learned_tests),
    "kitchen-sweep": ("kitchen-sweep-results.json", "completed_orders", kitchen_tests),
    "gate-visibility": ("gate-visibility-results.json", "completed_orders", level_tests),
    "gate-recipe": ("gate-recipe-results.json", "completed_orders", level_tests),
    "versus": ("versus-learned-results.json", "own_orders", versus_tests),
    "versus-tick": ("versus-learned-per-tick-results.json", "own_orders", versus_tests),
}


def primary_tests(results, design="learned"):
    """Run one design's primary family on its results dictionary."""
    _, metric, extract = DESIGNS[design]
    tests = []
    for labels, gate_seeds, random_seeds, gate_messages, random_messages in extract(results):
        tests.append(
            {
                **labels,
                "gate_messages": gate_messages,
                "random_messages": random_messages,
                **paired_bootstrap(gate_seeds, random_seeds),
            }
        )
    for test, adjusted in zip(tests, holm([test["p_value"] for test in tests])):
        test["holm_p_value"] = adjusted
        test["significant"] = adjusted < ALPHA
    return {
        "design": design,
        "metric": metric,
        "family_size": len(tests),
        "alpha": ALPHA,
        "interval_resamples": BOOTSTRAP_RESAMPLES,
        "p_value_resamples": P_VALUE_RESAMPLES,
        "tests": tests,
    }


def markdown(summary):
    """A README table of one primary family."""
    names = {"learned": "Table", "learned_linear": "Linear"}
    versus = summary["tests"] and "leak_rate" in summary["tests"][0]
    where = "Leak rate" if versus else "Layout"
    lines = [
        f"| Gate | {where} | Cost | Gate − matched random | 95% interval | Holm p |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for test in summary["tests"]:
        low, high = test["iqm_difference_95_percent_interval"]
        mark = " ✓" if test["significant"] else ""
        place = (
            f"{test['leak_rate']:g}"
            if versus
            else test["layout"].replace("_", " ").title()
        )
        lines.append(
            f"| {names.get(test['gate'], test['gate'])} "
            f"| {place} "
            f"| {test['message_cost']:.2f} "
            f"| {test['iqm_difference']:+.2f} "
            f"| {low:+.2f} to {high:+.2f} "
            f"| {test['holm_p_value']:.3f}{mark} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--design",
        choices=(*DESIGNS, "all"),
        default="learned",
        help="One family, or 'all' for every family from its default file.",
    )
    parser.add_argument("--results", type=Path, help="Defaults to the design's file.")
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    parser.add_argument("--markdown", action="store_true", help="Print a README table.")
    args = parser.parse_args()
    if args.design == "all":
        if args.results:
            parser.error("--results names one file; leave it out with --design all")
        designs = list(DESIGNS)
    else:
        designs = [args.design]
    summaries = {}
    for design in designs:
        results = args.results or Path(DESIGNS[design][0])
        summaries[design] = primary_tests(
            json.loads(results.read_text(encoding="utf-8")), design
        )
    summary = summaries if args.design == "all" else summaries[args.design]
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.markdown or not args.output:
        for design, family in summaries.items():
            if len(summaries) > 1:
                print(f"\n{design} ({family['metric']}, {family['family_size']} tests)\n")
            print(markdown(family))


if __name__ == "__main__":
    main()

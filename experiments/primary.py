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

Reads learned-results.json; it does not rerun any episodes.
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


def primary_tests(results):
    """Run the primary family on a learned-results.json dictionary."""
    tests = []
    for gate, reference in PRIMARY_GATES:
        for layout, layout_results in results["layouts"].items():
            for row in layout_results["cost_sweep"]:
                if gate not in row:
                    continue
                cost = row["message_cost"]
                tests.append(
                    {
                        "gate": gate,
                        "layout": layout,
                        "message_cost": cost,
                        "gate_messages": row[gate]["means"]["messages_sent"],
                        "random_messages": row[reference]["means"]["messages_sent"],
                        **paired_bootstrap(
                            adjusted_returns(row[gate], cost),
                            adjusted_returns(row[reference], cost),
                        ),
                    }
                )
    for test, adjusted in zip(tests, holm([test["p_value"] for test in tests])):
        test["holm_p_value"] = adjusted
        test["significant"] = adjusted < ALPHA
    return {
        "family_size": len(tests),
        "alpha": ALPHA,
        "interval_resamples": BOOTSTRAP_RESAMPLES,
        "p_value_resamples": P_VALUE_RESAMPLES,
        "tests": tests,
    }


def markdown(summary):
    """A README table of the primary family."""
    names = {"learned": "Table", "learned_linear": "Linear"}
    lines = [
        "| Gate | Layout | Cost | Gate − matched random | 95% interval | Holm p |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for test in summary["tests"]:
        low, high = test["iqm_difference_95_percent_interval"]
        mark = " ✓" if test["significant"] else ""
        lines.append(
            f"| {names.get(test['gate'], test['gate'])} "
            f"| {test['layout'].replace('_', ' ').title()} "
            f"| {test['message_cost']:.2f} "
            f"| {test['iqm_difference']:+.2f} "
            f"| {low:+.2f} to {high:+.2f} "
            f"| {test['holm_p_value']:.3f}{mark} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/learned-results.json"))
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    parser.add_argument("--markdown", action="store_true", help="Print a README table.")
    args = parser.parse_args()
    summary = primary_tests(json.loads(args.results.read_text(encoding="utf-8")))
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.markdown or not args.output:
        print(markdown(summary))


if __name__ == "__main__":
    main()

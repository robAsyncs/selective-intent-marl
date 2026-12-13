"""Orders completed: an outcome the message cost does not touch.

Adjusted reward subtracts the message cost, which we choose, so a gate that
sends less gains on it partly by construction. Completed orders depend only
on what the agents did. This script reads learned-results.json and reports,
on the held-out seeds:

- mean orders per episode for every condition and cost, with a bootstrap 95%
  interval, next to messages per episode
- paired differences in orders for each learned gate against silent, the
  heuristic and its matched random gate
- per-episode wins, ties and losses in orders against silent
- figures/orders-vs-messages.png: orders against messages per episode

Orders are whole numbers and most episodes tie, so this uses means; an IQM
would mostly discard the episodes that differ. It does not rerun episodes.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments import bootstrap_seeds, compare_paired, mean  # noqa: E402
from plots import CONDITIONS, GRID, LAYOUT_NAMES, MUTED, TEXT  # noqa: E402

FIXED = ("silent", "always_send", "conflict_rule")
LEARNED = (
    ("learned", "random_matched_to_learned"),
    ("learned_linear", "random_matched_to_learned_linear"),
)


def per_seed(source, metric):
    return {episode["seed"]: episode[metric] for episode in source["episodes"]}


def condition(layout_results, row, key):
    """Per-seed orders and messages for one condition at one cost row."""
    source = layout_results["baselines"].get(key) or row[key]
    return per_seed(source, "completed_orders"), per_seed(source, "messages_sent")


def mean_with_interval(values):
    seeds = sorted(values)
    return {
        "mean": mean(values[seed] for seed in seeds),
        "mean_95_percent_interval": bootstrap_seeds(
            seeds, lambda sample: mean(values[seed] for seed in sample)
        ),
    }


def record(trial, baseline):
    """Paired mean difference in orders and per-episode win/tie/loss."""
    paired = compare_paired(trial, baseline)
    return {
        "mean_difference": paired["mean_difference"],
        "mean_difference_95_percent_interval": paired["mean_difference_95_percent_interval"],
        "wins": sum(trial[seed] > baseline[seed] for seed in trial),
        "ties": sum(trial[seed] == baseline[seed] for seed in trial),
        "losses": sum(trial[seed] < baseline[seed] for seed in trial),
    }


def orders_summary(results):
    summary = {}
    for layout, layout_results in results["layouts"].items():
        rows = []
        for row in layout_results["cost_sweep"]:
            keys = FIXED + tuple(key for pair in LEARNED for key in pair if key in row)
            data = {key: condition(layout_results, row, key) for key in keys}
            entry = {
                "message_cost": row["message_cost"],
                "conditions": {
                    key: {
                        "orders": mean_with_interval(orders),
                        "mean_messages": mean(messages.values()),
                    }
                    for key, (orders, messages) in data.items()
                },
                "comparisons": {},
            }
            silent = data["silent"][0]
            entry["comparisons"]["conflict_rule_vs_silent"] = record(
                data["conflict_rule"][0], silent
            )
            for gate, matched in LEARNED:
                if gate not in data:
                    continue
                orders = data[gate][0]
                entry["comparisons"][f"{gate}_vs_silent"] = record(orders, silent)
                entry["comparisons"][f"{gate}_vs_conflict_rule"] = record(
                    orders, data["conflict_rule"][0]
                )
                entry["comparisons"][f"{gate}_vs_{matched}"] = record(orders, data[matched][0])
            rows.append(entry)
        summary[layout] = rows
    return summary


def plot_orders_vs_messages(summary, output):
    """One panel per layout: mean orders against mean messages per episode.

    Fixed gates are filled points. Each learned gate is a line through its
    four costs (hollow markers, ordered by messages), and its matched random
    gate is a dashed line in the same color. The x-axis is symmetric-log so silent's 0 messages fits next to
    always-send's 400.
    """
    layouts = list(summary)
    columns = min(3, len(layouts))
    rows = -(-len(layouts) // columns)
    figure, grid = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 4.2 * rows),
        constrained_layout=True, squeeze=False,
    )
    axes = [axis for row in grid for axis in row]
    for unused in axes[len(layouts):]:
        unused.set_visible(False)
    colors = {key: color for key, _, color in CONDITIONS}
    labels = {key: label for key, label, _ in CONDITIONS}
    for axis, layout in zip(axes, layouts):
        sweep = summary[layout]
        for key in FIXED:
            point = sweep[0]["conditions"][key]
            low, high = point["orders"]["mean_95_percent_interval"]
            axis.errorbar(
                point["mean_messages"], point["orders"]["mean"],
                yerr=[[point["orders"]["mean"] - low], [high - point["orders"]["mean"]]],
                fmt="o", color=colors[key], markersize=7, capsize=3, label=labels[key],
            )
        for gate, matched in LEARNED:
            if gate not in sweep[0]["conditions"]:
                continue
            for key, style, label in (
                (gate, "-", labels[gate]),
                (matched, "--", f"Random, {labels[gate].lower()} budget"),
            ):
                points = sorted(
                    (row["conditions"][key]["mean_messages"],
                     row["conditions"][key]["orders"]["mean"])
                    for row in sweep
                )
                axis.plot(
                    [x for x, _ in points], [y for _, y in points], style,
                    marker="o" if style == "-" else None, markersize=6,
                    markerfacecolor="white", markeredgewidth=1.8,
                    color=colors[gate], alpha=1.0 if style == "-" else 0.6,
                    linewidth=2 if style == "-" else 1.4, label=label, zorder=3,
                )
        orders = {
            round(row["conditions"][key]["orders"]["mean"], 6)
            for row in sweep for key in row["conditions"]
        }
        if len(orders) == 1:
            axis.text(
                0.5, 0.4, f"Every condition completes {orders.pop():.0f} orders",
                transform=axis.transAxes, ha="center", color=MUTED, fontsize=10,
            )
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlim(-0.3, 700)
        axis.set_title(LAYOUT_NAMES.get(layout, layout), loc="left", color=TEXT)
        axis.set_xlabel("Messages per episode (log scale)", color=MUTED)
        axis.set_ylabel("Orders completed per episode (mean, 95% interval)", color=MUTED)
        axis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, names, loc="outside upper center", ncols=4, frameon=False,
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def markdown(summary):
    names = {
        "silent": "Silent", "always_send": "Always send", "conflict_rule": "Heuristic",
        "learned": "Learned (table)", "learned_linear": "Learned (linear)",
    }
    lines = [
        "| Layout | Cost | " + " | ".join(names.values()) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in names) + " |",
    ]
    for layout, sweep in summary.items():
        for row in sweep:
            cells = []
            for key in names:
                if key not in row["conditions"]:
                    cells.append("–")
                    continue
                value = row["conditions"][key]
                cells.append(f"{value['orders']['mean']:.2f} ({value['mean_messages']:.1f})")
            lines.append(
                f"| {LAYOUT_NAMES.get(layout, layout)} | {row['message_cost']:.2f} | "
                + " | ".join(cells) + " |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/learned-results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/orders-results.json"))
    parser.add_argument("--figure", type=Path, default=Path("figures/orders-vs-messages.png"))
    parser.add_argument("--markdown", action="store_true", help="Print a README table.")
    args = parser.parse_args()
    summary = orders_summary(json.loads(args.results.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_orders_vs_messages(summary, args.figure)
    if args.markdown:
        print(markdown(summary))


if __name__ == "__main__":
    main()

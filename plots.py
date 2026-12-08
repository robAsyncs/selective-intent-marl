"""Plot communication-adjusted reward against message cost, and the benefit of
communication in the custom kitchens."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order, validated for color-vision deficiency. Every
# figure uses the same color for the same condition.
CONDITIONS = (
    ("silent", "Silent", "#257de0"),
    ("always_send", "Always send", "#f47230"),
    ("conflict_rule", "Heuristic", "#00b894"),
    ("learned", "Learned", "#f2a600"),
)
LAYOUT_NAMES = {
    "cramped_room": "Cramped Room",
    "coordination_ring": "Coordination Ring",
    "forced_coordination": "Forced Coordination",
    "asymmetric_advantages": "Asymmetric Advantages",
    "cramped_corridor": "Cramped Corridor",
    "one_recipe": "One recipe: intent visible",
    "two_recipe": "Two recipes: intent hidden",
}
# Benefit figure: the learned gate keeps its amber from the cost-sweep
# figure. Always-send's orange is too close to amber to share a panel
# (normal-vision difference 12.4 < 15), so it is drawn as a dashed neutral
# reference instead. Both lines are labeled directly.
BENEFITS = (
    ("learned_vs_silent", "Learned − silent", "#f2a600", "-"),
    ("always_send_vs_silent", "Always send − silent", "#6b6b6b", "--"),
)
# Always-send pays for 400 messages per episode and falls far below the others.
# It is drawn but left off scale so the selective conditions stay readable.
OFF_SCALE = {"always_send"}
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def spread_labels(positions, gap):
    """Move label heights apart by at least ``gap``, keeping their order."""
    order = sorted(range(len(positions)), key=lambda index: positions[index])
    placed = list(positions)
    for previous, current in zip(order, order[1:]):
        placed[current] = max(placed[current], placed[previous] + gap)
    return placed


def plot_cost_sweep(results, output):
    """Draw one panel per layout: IQM adjusted reward against message cost.

    Reads the ``cost_sweep`` rows written by ``experiments.py learned``. The
    y-range fits the selective conditions and their intervals. Conditions in
    OFF_SCALE are drawn anyway and labeled where they leave the panel.
    """
    layouts = list(results["layouts"])
    # At most three panels per row, so five layouts fit on a page.
    columns = min(3, len(layouts))
    rows = -(-len(layouts) // columns)
    figure, grid = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 4.2 * rows),
        constrained_layout=True, squeeze=False,
    )
    axes = [axis for row in grid for axis in row]
    for unused in axes[len(layouts):]:
        unused.set_visible(False)
    axes = axes[: len(layouts)]
    for axis, layout in zip(axes, layouts):
        sweep = results["layouts"][layout]["cost_sweep"]
        costs = [row["message_cost"] for row in sweep]
        series = {}
        for key, label, color in CONDITIONS:
            summaries = [row["adjusted_return"][key] for row in sweep]
            series[key] = (
                [summary["iqm"] for summary in summaries],
                [summary["iqm_95_percent_interval"][0] for summary in summaries],
                [summary["iqm_95_percent_interval"][1] for summary in summaries],
            )
        on_scale = [values for key, values in series.items() if key not in OFF_SCALE]
        bottom = min(min(low) for _, low, _ in on_scale)
        top = max(max(high) for _, _, high in on_scale)
        # A floor on the margin keeps a flat panel (every selective condition
        # at the same reward, as on Forced Coordination) from collapsing.
        margin = max(0.1 * (top - bottom), 5.0)
        bottom, top = bottom - margin, top + margin

        end_labels = []
        for key, label, color in CONDITIONS:
            iqms, low, high = series[key]
            axis.fill_between(costs, low, high, color=color, alpha=0.12, linewidth=0)
            axis.plot(
                costs, iqms, color=color, linewidth=2, marker="o", markersize=5,
                label=label,
            )
            if key in OFF_SCALE:
                # Label where the line leaves the bottom of the panel.
                for (x0, y0), (x1, y1) in zip(zip(costs, iqms), zip(costs[1:], iqms[1:])):
                    if y0 >= bottom > y1:
                        exit_cost = x0 + (y0 - bottom) / (y0 - y1) * (x1 - x0)
                        axis.annotate(
                            f"{label} (off scale)", (exit_cost, bottom),
                            xytext=(6, 8), textcoords="offset points",
                            fontsize=9, color=TEXT,
                        )
                        break
                else:
                    end_labels.append((iqms[-1], label))
            else:
                end_labels.append((iqms[-1], label))
        # Lines that end at the same value share one label instead of overlapping.
        merged = {}
        for height, label in end_labels:
            merged.setdefault(round(height, 6), []).append(label)
        end_labels = [
            (height, labels[0] if len(labels) == 1 else ", ".join(
                [labels[0]] + [name.lower() for name in labels[1:]]
            ))
            for height, labels in merged.items()
        ]
        heights = spread_labels([height for height, _ in end_labels], 0.06 * (top - bottom))
        for height, (_, label) in zip(heights, end_labels):
            axis.annotate(
                label, (costs[-1], height), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT,
            )
        axis.set_ylim(bottom, top)
        axis.set_title(LAYOUT_NAMES.get(layout, layout), color=TEXT, fontsize=11, loc="left")
        axis.set_xlabel("Cost per message", color=MUTED)
        axis.set_xticks(costs)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
        axis.tick_params(colors=MUTED, labelsize=9)
        axis.set_xlim(costs[0], costs[-1] + 0.3 * (costs[-1] - costs[0]))
    for axis in axes[::columns]:
        axis.set_ylabel("Adjusted reward (IQM, 95% interval)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=9, loc="outside upper left",
        ncols=len(CONDITIONS),
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_kitchen_benefit(results, output):
    """Benefit of communication over silence against message cost, per kitchen.

    Reads ``experiments.py kitchen-sweep`` results. Each panel shows the paired
    IQM difference in adjusted reward from silence, with its bootstrap 95%
    interval, for the learned gate and always-send. The panels share a y-axis
    fitted to the learned gate and to always-send at the first cost.
    Always-send pays for 400 messages, so it leaves the panel as cost rises,
    and is labeled where it does.
    """
    layouts = list(results["layouts"])
    figure, axes = plt.subplots(
        1, len(layouts), figsize=(5.2 * len(layouts), 4.2),
        constrained_layout=True, sharey=True, squeeze=False,
    )
    axes = axes[0]
    series = {}
    for layout in layouts:
        sweep = results["layouts"][layout]["cost_sweep"]
        for key, *_ in BENEFITS:
            comparisons = [row["comparisons"][key] for row in sweep]
            series[layout, key] = (
                [row["message_cost"] for row in sweep],
                [c["iqm_difference"] for c in comparisons],
                [c["iqm_difference_95_percent_interval"][0] for c in comparisons],
                [c["iqm_difference_95_percent_interval"][1] for c in comparisons],
            )
    fitted = [0.0]
    for (layout, key), (_, iqms, low, high) in series.items():
        fitted += low + high if key == "learned_vs_silent" else [low[0], high[0]]
    margin = max(0.1 * (max(fitted) - min(fitted)), 2.0)
    bottom, top = min(fitted) - margin, max(fitted) + margin
    for axis, layout in zip(axes, layouts):
        axis.axhline(0, color=MUTED, linewidth=0.8)
        end_labels = []
        for key, label, color, style in BENEFITS:
            costs, iqms, low, high = series[layout, key]
            axis.fill_between(costs, low, high, color=color, alpha=0.14, linewidth=0)
            axis.plot(
                costs, iqms, color=color, linewidth=2, linestyle=style,
                marker="o", markersize=5, label=label,
            )
            for (x0, y0), (x1, y1) in zip(zip(costs, iqms), zip(costs[1:], iqms[1:])):
                if y0 >= bottom > y1:
                    exit_cost = x0 + (y0 - bottom) / (y0 - y1) * (x1 - x0)
                    axis.annotate(
                        f"{label} (off scale)", (exit_cost, bottom),
                        xytext=(6, 8), textcoords="offset points",
                        fontsize=9, color=TEXT,
                    )
                    break
            else:
                end_labels.append((iqms[-1], label))
        heights = spread_labels([h for h, _ in end_labels], 0.06 * (top - bottom))
        for height, (_, label) in zip(heights, end_labels):
            axis.annotate(
                label, (costs[-1], height), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT,
            )
        axis.set_ylim(bottom, top)
        axis.set_title(LAYOUT_NAMES.get(layout, layout), color=TEXT, fontsize=11, loc="left")
        axis.set_xlabel("Cost per message", color=MUTED)
        # Costs bunch up near zero, so only every cost from 0.25 apart is labeled.
        ticks = [cost for cost in costs if cost == 0 or cost >= 0.25]
        axis.set_xticks(ticks, [f"{cost:g}" for cost in ticks])
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
        axis.tick_params(colors=MUTED, labelsize=9)
        axis.set_xlim(costs[0], costs[-1] + 0.45 * (costs[-1] - costs[0] or 1))
    axes[0].set_ylabel("Adjusted reward gain over silence (IQM, 95% interval)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=9, loc="outside upper left",
        ncols=len(BENEFITS),
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("learned-results.json"))
    parser.add_argument("--output", type=Path, default=Path("figures/cost-sweep.png"))
    parser.add_argument(
        "--figure", choices=("cost-sweep", "kitchen-benefit"), default="cost-sweep",
        help="cost-sweep reads learned-results.json; kitchen-benefit reads the "
        "kitchen sweep results.",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    if args.figure == "kitchen-benefit":
        plot_kitchen_benefit(results, args.output)
    else:
        plot_cost_sweep(results, args.output)


if __name__ == "__main__":
    main()

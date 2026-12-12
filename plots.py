"""Plot each condition's results against message cost, and the custom-kitchen figures.

With the default --figure cost-sweep, draws four figures from
learned-results.json: adjusted reward (cost-sweep.png), blocked moves
(blocked-moves.png), duplicate commitments (duplicate-commitments.png) and
messages per episode (messages.png). --figure kitchen-benefit plots the
benefit of communication in the custom kitchens, --figure gate-visibility
the gate visibility results and --figure gate-recipe the gate recipe results.
"""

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
    ("learned", "Learned (table)", "#f2a600"),
    ("learned_linear", "Learned (linear)", "#8b5cf6"),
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
# Gate D visibility figure. Three colored gates use the first three slots of
# the validated palette, which pass every pair check (all-pairs CVD 12.6,
# normal vision 23.0). The fixed references are neutral and told apart by
# line style and direct labels. Orange and aqua sit below 3:1 contrast, so
# every line is labeled directly and the README carries the table.
VISIBILITY_GATES = (
    ("learned", "Learned, visibility", "#f47230", "-", "o"),
    ("learned_without_visibility", "Learned, no visibility", "#257de0", "-", "s"),
    ("random_matched_to_learned", "Matched random", "#00b894", "-", "^"),
    ("conflict_rule", "Heuristic", "#6b6b6b", "-.", "D"),
    ("always_send", "Always send", "#6b6b6b", "--", "v"),
    ("watching", "Watching", "#6b6b6b", ":", "x"),
)
# Gate D recipe figure: the same slots and references, with the recipe gate
# in the first slot and the original features in the second. The gate with
# visibility and recipe features is left to the README table.
RECIPE_GATES = (
    ("learned", "Learned, recipe", "#f47230", "-", "o"),
    ("learned_original", "Learned, original", "#257de0", "-", "s"),
    *VISIBILITY_GATES[2:],
)
LEVEL_NAMES = {
    "full": "Full",
    "hidden_item": "Item hidden",
    "view_1": "View range 1",
    "blind": "Blind",
}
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


def reward_series(layout_results, key):
    """IQM adjusted reward and its interval at each cost, or None if missing."""
    sweep = layout_results["cost_sweep"]
    if any(key not in row["adjusted_return"] for row in sweep):
        return None
    summaries = [row["adjusted_return"][key] for row in sweep]
    return (
        [summary["iqm"] for summary in summaries],
        [summary["iqm_95_percent_interval"][0] for summary in summaries],
        [summary["iqm_95_percent_interval"][1] for summary in summaries],
    )


def coordination_series(metric):
    """Series reader for one coordination count, such as blocked moves."""

    def series(layout_results, key):
        sweep = layout_results["cost_sweep"]
        if any(key not in row["coordination"][metric]["summaries"] for row in sweep):
            return None
        summaries = [row["coordination"][metric]["summaries"][key] for row in sweep]
        return (
            [summary["iqm"] for summary in summaries],
            [summary["iqm_95_percent_interval"][0] for summary in summaries],
            [summary["iqm_95_percent_interval"][1] for summary in summaries],
        )

    return series


def message_series(layout_results, key):
    """IQM messages per episode at each cost. The results store no interval."""
    sweep = layout_results["cost_sweep"]
    if key in layout_results["baselines"]:
        values = [layout_results["baselines"][key]["iqms"]["messages_sent"]] * len(sweep)
    elif all(key in row for row in sweep):
        values = [row[key]["iqms"]["messages_sent"] for row in sweep]
    else:
        return None
    return values, values, values


def plot_cost_sweep(results, output):
    """Draw IQM adjusted reward against message cost. See plot_by_cost."""
    plot_by_cost(results, output, reward_series, "Adjusted reward (IQM, 95% interval)")


def plot_by_cost(results, output, read_series, ylabel, off_scale=OFF_SCALE, margin_floor=5.0):
    """Draw one panel per layout: a per-condition value against message cost.

    Reads the ``cost_sweep`` rows written by ``experiments.py learned``.
    ``read_series(layout_results, key)`` returns (values, lows, highs) per
    cost, or None for a condition the results lack, which is left out. The
    y-range fits the conditions not in ``off_scale`` and their intervals.
    Conditions in ``off_scale`` are drawn anyway and labeled where they
    leave the panel.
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
    drawn = [
        condition for condition in CONDITIONS
        if all(read_series(results["layouts"][layout], condition[0]) for layout in layouts)
    ]
    for axis, layout in zip(axes, layouts):
        sweep = results["layouts"][layout]["cost_sweep"]
        costs = [row["message_cost"] for row in sweep]
        series = {
            key: read_series(results["layouts"][layout], key) for key, _, _ in drawn
        }
        on_scale = [values for key, values in series.items() if key not in off_scale]
        bottom = min(min(low) for _, low, _ in on_scale)
        top = max(max(high) for _, _, high in on_scale)
        # A floor on the margin keeps a flat panel (every selective condition
        # at the same reward, as on Forced Coordination) from collapsing.
        margin = max(0.1 * (top - bottom), margin_floor)
        bottom, top = bottom - margin, top + margin

        end_labels = []
        for key, label, color in drawn:
            iqms, low, high = series[key]
            axis.fill_between(costs, low, high, color=color, alpha=0.12, linewidth=0)
            axis.plot(
                costs, iqms, color=color, linewidth=2, marker="o", markersize=5,
                label=label,
            )
            if key in off_scale:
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
                    if not bottom <= iqms[-1] <= top:
                        # Entirely off the panel, such as always-send's 400
                        # messages: label it at the edge it lies beyond.
                        edge = top if iqms[-1] > top else bottom
                        axis.annotate(
                            f"{label}: {iqms[-1]:g} (off scale)", (costs[0], edge),
                            xytext=(6, -12 if edge == top else 8),
                            textcoords="offset points", fontsize=9, color=TEXT,
                        )
                    else:
                        end_labels.append((iqms[-1], label))
            else:
                end_labels.append((iqms[-1], label))
        # Lines that end at the same value share one label instead of overlapping.
        merged = {}
        for height, label in end_labels:
            merged.setdefault(round(height, 6), []).append(label)
        def merged_label(labels):
            if len(labels) == 1:
                return labels[0]
            if len(labels) == len(drawn):
                return "All conditions"
            # Two names per line keeps long merged labels from widening the grid.
            names = [labels[0]] + [name.lower() for name in labels[1:]]
            return ",\n".join(
                ", ".join(names[start : start + 2]) for start in range(0, len(names), 2)
            )

        end_labels = [(height, merged_label(labels)) for height, labels in merged.items()]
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
        axis.set_ylabel(ylabel, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=9, loc="outside upper left",
        ncols=len(drawn),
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


def plot_gate_visibility(results, output, cost, gates=VISIBILITY_GATES):
    """Messages and orders per episode against observation level, one line per gate.

    Reads ``gate_visibility.py`` results at one message cost, or
    ``gate_recipe.py`` results with ``gates=RECIPE_GATES``. Levels run from
    most to least the watcher sees. Points are IQMs; the orders panel shades
    the bootstrap 95% interval of the three gates that change with the
    cost. Always-send's 400 messages are left off the messages panel and
    named in its title.
    """
    levels = list(results["results"])
    rows = {}
    for level in levels:
        matches = [
            row for row in results["results"][level]["cost_sweep"]
            if row["message_cost"] == cost
        ]
        if not matches:
            raise ValueError(f"No cost {cost} at level {level}")
        rows[level] = matches[0]
    x = list(range(len(levels)))
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    panels = (
        ("messages_sent", "Messages per episode (IQM)", {"always_send"}),
        ("completed_orders", "Orders completed per episode (IQM, 95% interval)", set()),
    )
    for axis, (metric, ylabel, skip) in zip(axes, panels):
        ends = []
        for key, label, color, style, marker in gates:
            if key in skip:
                continue
            summaries = [rows[level]["summaries"][metric][key] for level in levels]
            values = [summary["iqm"] for summary in summaries]
            colored = not color == MUTED
            if metric == "completed_orders" and colored:
                axis.fill_between(
                    x,
                    [summary["iqm_95_percent_interval"][0] for summary in summaries],
                    [summary["iqm_95_percent_interval"][1] for summary in summaries],
                    color=color, alpha=0.12, linewidth=0,
                )
            axis.plot(
                x, values, color=color, linestyle=style, marker=marker,
                linewidth=2 if colored else 1.4, markersize=8 if colored else 6,
                markerfacecolor=color, markeredgecolor="white", markeredgewidth=1.2,
                label=label,
            )
            ends.append((values[-1], label))
        bottom, top = axis.get_ylim()
        heights = spread_labels([h for h, _ in ends], 0.055 * (top - bottom))
        for height, (_, label) in zip(heights, ends):
            axis.annotate(
                label, (x[-1], height), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT,
            )
        axis.set_xticks(x, [LEVEL_NAMES.get(level, level) for level in levels])
        axis.set_xlim(-0.2, x[-1] + 1.15)
        axis.set_xlabel("What the receiver sees of the sender (most to least)", color=MUTED)
        axis.set_ylabel(ylabel, color=MUTED)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
        axis.tick_params(colors=MUTED, labelsize=9)
    axes[0].set_title(
        f"Messages (always send: 400, off scale), cost {cost:g}",
        color=TEXT, fontsize=11, loc="left",
    )
    axes[1].set_title(f"Orders, cost {cost:g}", color=TEXT, fontsize=11, loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=9, loc="outside upper left",
        ncols=len(gates),
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("learned-results.json"))
    parser.add_argument("--output", type=Path, default=Path("figures/cost-sweep.png"))
    parser.add_argument(
        "--figure",
        choices=("cost-sweep", "kitchen-benefit", "gate-visibility", "gate-recipe"),
        default="cost-sweep",
        help="cost-sweep reads learned-results.json; kitchen-benefit reads the "
        "kitchen sweep results; gate-visibility reads gate_visibility.py results "
        "and gate-recipe gate_recipe.py results.",
    )
    parser.add_argument(
        "--cost", type=float, default=0.1,
        help="Message cost for gate-visibility and gate-recipe.",
    )
    parser.add_argument(
        "--figures", type=Path, default=Path("figures"),
        help="Folder for the coordination and message figures (cost-sweep only).",
    )
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.figure == "gate-visibility":
        plot_gate_visibility(results, args.output, args.cost)
        return
    if args.figure == "gate-recipe":
        plot_gate_visibility(results, args.output, args.cost, RECIPE_GATES)
        return
    if args.figure == "kitchen-benefit":
        plot_kitchen_benefit(results, args.output)
        return
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_cost_sweep(results, args.output)
    plot_by_cost(
        results, args.figures / "blocked-moves.png",
        coordination_series("blocked_moves"), "Blocked moves per episode (IQM, 95% interval)",
        off_scale=(),
    )
    plot_by_cost(
        results, args.figures / "duplicate-commitments.png",
        coordination_series("duplicate_commitments"),
        "Duplicate commitments per episode (IQM, 95% interval)",
        off_scale=(), margin_floor=1.0,
    )
    # Always-send sends 400 messages per episode, far above the others.
    plot_by_cost(
        results, args.figures / "messages.png", message_series,
        "Messages per episode (IQM)", margin_floor=1.0,
    )


if __name__ == "__main__":
    main()

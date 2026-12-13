"""Plot own orders and messages against the leak rate for every 2v2 gate."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plots import CONDITIONS, GRID, MUTED, TEXT  # noqa: E402

# CONDITIONS includes Gate E (learned_linear), so the results must too. Gate
# D's matched random gate is gray, apart from Gate E's purple.
GATES = CONDITIONS + (("random_matched_to_learned", "Random (matched to table)", MUTED),)
PANELS = (("own_orders", "Own orders per episode (IQM)"), ("messages_sent", "Messages per episode (IQM)"))
# Always-send's 400 messages would flatten the other gates' lines.
MESSAGE_CEILING = 80


def plot_leak_sweep(results, output):
    """One column per message cost; rows are own orders and messages against p."""
    costs = sorted({row["message_cost"] for row in results["sweep"]})
    figure, grid = plt.subplots(
        len(PANELS), len(costs), figsize=(4.0 * len(costs), 7.2),
        constrained_layout=True, squeeze=False, sharey="row",
    )
    for column, cost in enumerate(costs):
        rows = sorted(
            (row for row in results["sweep"] if row["message_cost"] == cost),
            key=lambda row: row["leak_rate"],
        )
        rates = [row["leak_rate"] for row in rows]
        for line, (metric, label) in enumerate(PANELS):
            axis = grid[line][column]
            for name, title, color in GATES:
                summaries = [row["summaries"][metric][name] for row in rows]
                values = [s["iqm"] for s in summaries]
                low = [s["iqm_95_percent_interval"][0] for s in summaries]
                high = [s["iqm_95_percent_interval"][1] for s in summaries]
                axis.plot(rates, values, marker="o", color=color, label=title, linewidth=2)
                axis.fill_between(rates, low, high, color=color, alpha=0.15, linewidth=0)
            if metric == "messages_sent":
                axis.set_ylim(-3, MESSAGE_CEILING)
                axis.annotate(
                    "Always send: 400", (0.98, 0.97), xycoords="axes fraction",
                    ha="right", va="top", color=MUTED, fontsize=9,
                )
            axis.set_xticks(rates)
            axis.grid(color=GRID)
            axis.tick_params(colors=TEXT)
            if line == len(PANELS) - 1:
                axis.set_xlabel("Leak probability p", color=TEXT)
            if line == 0:
                axis.set_title(f"Message cost {cost:g}", color=TEXT)
            if column == 0:
                axis.set_ylabel(label, color=TEXT)
    handles, labels = grid[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(GATES), frameon=False)
    figure.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("versus-learned-results.json"))
    parser.add_argument("--output", type=Path, default=Path("figures/versus-leak-sweep.png"))
    args = parser.parse_args()
    plot_leak_sweep(json.loads(args.results.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()

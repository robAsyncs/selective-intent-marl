"""Aggregate results: interquartile mean (IQM) with bootstrap 95% CIs, plus plots.

Usage:
    python -m cacl.analysis --episodes results/episodes.csv --out results
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

METRICS = {
    "reward": "Team reward",
    "soups": "Orders completed",
    "blocked": "Blocked moves",
    "duplicate_steps": "Duplicate-task steps",
    "messages": "Messages / episode",
}
BASE_ORDER = ["never", "always", "heuristic"]


def pretty_layout(name: str) -> str:
    return " ".join(w.capitalize() for w in name.split("_"))


def pretty_cond(name: str) -> str:
    return name[:1].upper() + name[1:]


def iqm(x: np.ndarray) -> float:
    return float(sps.trim_mean(x, 0.25))


def iqm_ci(x: np.ndarray, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """IQM with bootstrap 95% CI via rliable (falls back to a plain percentile bootstrap)."""
    x = np.asarray(x, dtype=float)
    try:
        from rliable import library as rly
        from rliable import metrics as rlm

        np.random.seed(seed)
        point, ci = rly.get_interval_estimates(
            {"x": x[:, None]}, lambda s: np.array([rlm.aggregate_iqm(s)]), reps=reps)
        return float(point["x"][0]), float(ci["x"][0, 0]), float(ci["x"][1, 0])
    except Exception:  # pragma: no cover - rliable/arch version issues
        pass
    rng = np.random.default_rng(seed)
    boots = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(reps)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return iqm(x), float(lo), float(hi)


def label(row) -> str:
    return row.condition if pd.isna(row.train_cost) else f"{row.condition.replace('learned_', 'learned-')} c={row.train_cost:g}"


def summarize(df: pd.DataFrame, eval_costs: list[float]) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df.apply(label, axis=1)
    out = []
    for (layout, lab), g in df.groupby(["layout", "label"], sort=False):
        rec = {"layout": layout, "condition": lab, "n": len(g)}
        for m in METRICS:
            v, lo, hi = iqm_ci(g[m].values)
            rec[m], rec[f"{m}_lo"], rec[f"{m}_hi"] = v, lo, hi
        for c in eval_costs:
            v, lo, hi = iqm_ci((g.reward - c * g.messages).values)
            rec[f"adj_reward_c{c:g}"], rec[f"adj_reward_c{c:g}_lo"], rec[f"adj_reward_c{c:g}_hi"] = v, lo, hi
        out.append(rec)
    return pd.DataFrame(out)


def plot_bars(summary: pd.DataFrame, out: Path):
    layouts = list(summary.layout.unique())
    fig, axes = plt.subplots(len(METRICS), len(layouts), figsize=(4.2 * len(layouts), 2.6 * len(METRICS)),
                             squeeze=False)
    for j, layout in enumerate(layouts):
        s = summary[summary.layout == layout]
        for i, (m, title) in enumerate(METRICS.items()):
            ax = axes[i, j]
            y = s[m].values
            err = np.vstack([y - s[f"{m}_lo"].values, s[f"{m}_hi"].values - y])
            colors = ["#9a9a9a" if c == "never" else "#2f6fdb" if c == "always" else "#2e9b57" if c == "heuristic"
                      else "#6b4fd8" for c in s.condition]
            ax.bar(range(len(s)), y, yerr=err, color=colors, capsize=3)
            ax.set_xticks(range(len(s)))
            ax.set_xticklabels([pretty_cond(c) for c in s.condition], rotation=60, ha="right", fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(title, fontsize=9)
            if i == 0:
                ax.set_title(pretty_layout(layout), fontsize=10)
    fig.suptitle("IQM with bootstrap 95% CI", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "metrics_by_condition.png", dpi=150)
    plt.close(fig)


def plot_pareto(summary: pd.DataFrame, out: Path):
    layouts = list(summary.layout.unique())
    fig, axes = plt.subplots(1, len(layouts), figsize=(4.6 * len(layouts), 3.8), squeeze=False)
    for j, layout in enumerate(layouts):
        ax = axes[0, j]
        s = summary[summary.layout == layout]
        for name, marker, color in (("never", "o", "#9a9a9a"), ("always", "s", "#2f6fdb"), ("heuristic", "D", "#2e9b57")):
            r = s[s.condition == name]
            if len(r):
                ax.errorbar(r.messages, r.reward, yerr=[r.reward - r.reward_lo, r.reward_hi - r.reward],
                            fmt=marker, color=color, label=pretty_cond(name), capsize=3, ms=7)
        for mode, color in (("counterfactual", "#6b4fd8"), ("td", "#d9731a")):
            r = s[s.condition.str.startswith(f"learned-{mode}")].copy()
            if not len(r):
                continue
            r["c"] = r.condition.str.extract(r"c=([\d.]+)").astype(float)
            r = r.sort_values("messages")
            ax.errorbar(r.messages, r.reward, yerr=[r.reward - r.reward_lo, r.reward_hi - r.reward],
                        fmt="-o", color=color, label=f"Learned ({mode})", capsize=2, ms=5)
            for _, row in r.iterrows():
                ax.annotate(f"c={row.c:g}", (row.messages, row.reward), fontsize=7, xytext=(4, -10),
                            textcoords="offset points", color=color)
        ax.set_title(pretty_layout(layout), fontsize=10)
        ax.set_xlabel("Messages per episode (IQM)")
        ax.set_ylabel("Team reward (IQM)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "reward_vs_messages.png", dpi=150)
    plt.close(fig)


def plot_cost_sensitivity(summary: pd.DataFrame, eval_costs: list[float], out: Path):
    layouts = list(summary.layout.unique())
    fig, axes = plt.subplots(1, len(layouts), figsize=(4.6 * len(layouts), 3.6), squeeze=False)
    for j, layout in enumerate(layouts):
        ax = axes[0, j]
        s = summary[summary.layout == layout]
        for name, color in (("never", "#9a9a9a"), ("always", "#2f6fdb"), ("heuristic", "#2e9b57")):
            r = s[s.condition == name]
            if len(r):
                ax.plot(eval_costs, [r[f"adj_reward_c{c:g}"].iloc[0] for c in eval_costs], "-o", color=color,
                        label=pretty_cond(name), ms=4)
        # learned gate trained AT each cost, evaluated at that same cost
        for mode, color in (("counterfactual", "#6b4fd8"), ("td", "#d9731a")):
            ys = []
            for c in eval_costs:
                r = s[s.condition == f"learned-{mode} c={c:g}"]
                ys.append(r[f"adj_reward_c{c:g}"].iloc[0] if len(r) else np.nan)
            if not np.all(np.isnan(ys)):
                ax.plot(eval_costs, ys, "-o", color=color, label=f"Learned ({mode}, trained at c)", ms=4)
        ax.set_title(pretty_layout(layout), fontsize=10)
        ax.set_xlabel("Message cost c")
        ax.set_ylabel("reward − c × messages (IQM)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "cost_sensitivity.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, default=Path("results/episodes.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--costs", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0, 4.0])
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    df = pd.read_csv(args.episodes)
    summary = summarize(df, args.costs)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    plot_bars(summary, args.out)
    plot_pareto(summary, args.out)
    plot_cost_sensitivity(summary, args.costs, args.out)

    cols = ["layout", "condition", "reward", "blocked", "duplicate_steps", "messages"]
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(summary[cols].round(1).to_string(index=False))
    print(f"\nwrote {args.out / 'summary.csv'} and plots to {args.out}/")


if __name__ == "__main__":
    main()

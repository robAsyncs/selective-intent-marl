"""Evaluate every communication condition on every layout over many seeds.

Writes one row per (layout, condition, seed) episode to results/episodes.csv.

Usage:
    python -m cacl.run_experiments                      # all layouts, all conditions
    python -m cacl.run_experiments --seeds 20 --modes counterfactual td
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .gates import AlwaysGate, HeuristicGate, LearnedGate, NeverGate
from .kitchen import LAYOUTS, Kitchen
from .team import Team
from .train_gate import gate_path


def conditions(layout: str, gate_dir: Path, modes: list[str], costs: list[float]):
    yield "never", None, NeverGate()
    yield "always", None, AlwaysGate()
    yield "heuristic", None, HeuristicGate()
    for mode in modes:
        for c in costs:
            p = gate_path(gate_dir, layout, mode, c)
            if p.exists():
                yield f"learned_{mode}", c, LearnedGate.load(p)
            else:
                print(f"  (missing {p}, skipping)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", nargs="+", default=list(LAYOUTS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--costs", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--modes", nargs="+", default=["counterfactual"])
    ap.add_argument("--horizon", type=int, default=400)
    ap.add_argument("--gates", type=Path, default=Path("results/gates"))
    ap.add_argument("--out", type=Path, default=Path("results/episodes.csv"))
    args = ap.parse_args()

    rows = []
    for layout in args.layout:
        kitchen = Kitchen(layout)
        for cond, cost, gate in conditions(layout, args.gates, args.modes, args.costs):
            t0 = time.time()
            for seed in range(args.seeds):
                # Same seed => same start positions and same action noise across conditions.
                stats = Team(kitchen, (gate, gate), seed=seed, horizon=args.horizon).run()
                rows.append({"layout": layout, "condition": cond, "train_cost": cost, "seed": seed, **stats})
            label = cond if cost is None else f"{cond} (c={cost:g})"
            sub = pd.DataFrame(rows[-args.seeds:])
            print(f"{layout:20s} {label:28s} reward={sub.reward.mean():6.1f}  blocked={sub.blocked.mean():6.1f}  "
                  f"dup={sub.duplicate_steps.mean():5.1f}  msgs={sub.messages.mean():6.1f}  ({time.time() - t0:.1f}s)",
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} episodes to {args.out}")


if __name__ == "__main__":
    main()

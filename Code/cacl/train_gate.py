"""Train the learned communication gate.

Two training modes:

counterfactual (default)
    1. Collect a dataset of (features, benefit) with counterfactual rollouts. The labels do
       not depend on the message cost c, so one dataset serves every c.
    2. For each c, run approximate Q-learning updates over the dataset:
           target(speak)  = benefit - c
           target(silent) = 0
           w_a <- w_a + lr * (target - w_a . f) * f
td
    Standard online approximate Q-learning with no rollouts:
           r = team reward - alpha*blocked - beta*duplicate - c*[spoke]
           w_a <- w_a + lr * (r + gamma * max_a' Q(s', a') - Q(s, a)) * f(s)

Usage:
    python -m cacl.train_gate --layout cramped_room --costs 0 0.5 1 2 4
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .counterfactual import ALPHA, BETA, K_STEPS, label
from .features import N_FEATURES
from .gates import SILENT, SPEAK, Gate, HeuristicGate, LearnedGate, NeverGate
from .kitchen import LAYOUTS, Kitchen
from .team import Team

TRAIN_SEED_OFFSET = 10_000  # training seeds never overlap evaluation seeds


class RandomGate(Gate):
    name = "random"

    def __init__(self, p: float, seed: int):
        self.p, self.rng = p, np.random.default_rng(seed)

    def decide(self, ctx, f):
        return bool(self.rng.random() < self.p)


def behaviour_gate(ep: int) -> Gate:
    """Cycle through behaviour policies so the dataset covers silent, chatty and selective states."""
    kind = ep % 3
    if kind == 0:
        return NeverGate()
    if kind == 1:
        return HeuristicGate()
    return RandomGate(0.5, seed=ep)


def collect_dataset(kitchen: Kitchen, episodes: int, label_prob: float, k: int, horizon: int,
                    seed: int = 0, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X, y = [], []
    for ep in range(episodes):
        g = behaviour_gate(ep)
        team = Team(kitchen, (g, g), seed=TRAIN_SEED_OFFSET + seed * 1000 + ep, horizon=horizon)
        t0 = time.time()
        while not team.done:
            if rng.random() < label_prob:
                for i in (0, 1):
                    f, b = label(team, i, k=k)
                    X.append(f)
                    y.append(b)
            team.step()
        if verbose:
            print(f"  [{kitchen.layout}] episode {ep + 1}/{episodes} ({g.name}): "
                  f"{len(y)} labels, {time.time() - t0:.1f}s", flush=True)
    return np.asarray(X), np.asarray(y)


def fit_counterfactual(X: np.ndarray, y: np.ndarray, cost: float, epochs: int = 30, lr: float = 0.05,
                       seed: int = 0) -> LearnedGate:
    gate = LearnedGate(X.shape[1])
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        step_lr = lr / (1 + ep)  # decaying step size
        for j in rng.permutation(len(y)):
            gate.update(X[j], SPEAK, y[j] - cost, step_lr)
            gate.update(X[j], SILENT, 0.0, step_lr)
    return gate


def train_td(kitchen: Kitchen, cost: float, episodes: int, horizon: int, lr: float = 0.02,
             gamma: float = 0.9, explore: float = 0.1, seed: int = 0, verbose: bool = True) -> LearnedGate:
    gate = LearnedGate(N_FEATURES, explore=explore, seed=seed)
    for ep in range(episodes):
        team = Team(kitchen, (gate, gate), seed=TRAIN_SEED_OFFSET + seed * 1000 + ep, horizon=horizon)
        team.record = True
        prev = [None, None]  # per agent: (features, action, accumulated reward)
        while not team.done:
            n_before = len(team.decisions)
            info = team.step()
            step_r = info["sparse"] + info["shaped"] - ALPHA * info["blocked"] - BETA * info["dup"]
            for d in team.decisions[n_before:]:
                i, a = d.agent, int(d.speak)
                if prev[i] is not None:
                    pf, pa, pr = prev[i]
                    target = pr + gamma * float(np.max(gate.q(d.features)))
                    gate.update(pf, pa, target, lr)
                prev[i] = (d.features, a, step_r - cost * a)
            team.decisions.clear()
        for i in (0, 1):  # terminal update
            if prev[i] is not None:
                pf, pa, pr = prev[i]
                gate.update(pf, pa, pr, lr)
        if verbose and (ep + 1) % 5 == 0:
            print(f"  [{kitchen.layout} c={cost}] td episode {ep + 1}/{episodes}: "
                  f"reward={team.stats.reward:.0f} msgs={team.stats.messages}", flush=True)
    gate.explore = 0.0
    return gate


def gate_path(out: Path, layout: str, mode: str, cost: float) -> Path:
    return out / f"{layout}_{mode}_c{cost:g}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", nargs="+", default=list(LAYOUTS))
    ap.add_argument("--costs", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--mode", choices=["counterfactual", "td"], default="counterfactual")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--label-prob", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=K_STEPS)
    ap.add_argument("--horizon", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("results/gates"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for layout in args.layout:
        kitchen = Kitchen(layout)
        if args.mode == "counterfactual":
            print(f"Collecting counterfactual labels for {layout} ...")
            X, y = collect_dataset(kitchen, args.episodes, args.label_prob, args.k, args.horizon, args.seed)
            np.savez(args.out / f"{layout}_dataset.npz", X=X, y=y)
            nz = np.mean(np.abs(y) > 1e-9)
            print(f"  {len(y)} labels; mean benefit {y.mean():.3f}; non-zero {nz:.1%}; "
                  f"p90 {np.percentile(y, 90):.2f}; max {y.max():.2f}")
            for c in args.costs:
                gate = fit_counterfactual(X, y, c, seed=args.seed)
                speak_rate = np.mean([gate.q(x)[SPEAK] > gate.q(x)[SILENT] for x in X])
                gate.save(gate_path(args.out, layout, args.mode, c),
                          meta={"layout": layout, "cost": c, "mode": args.mode, "n_labels": len(y),
                                "train_speak_rate": float(speak_rate)})
                print(f"  c={c:g}: would speak on {speak_rate:.1%} of training decisions")
        else:
            for c in args.costs:
                gate = train_td(kitchen, c, args.episodes, args.horizon, seed=args.seed)
                gate.save(gate_path(args.out, layout, args.mode, c),
                          meta={"layout": layout, "cost": c, "mode": args.mode})


if __name__ == "__main__":
    main()

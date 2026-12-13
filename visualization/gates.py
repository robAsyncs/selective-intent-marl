"""Communication gates: decide, at each decision, whether to send my intention."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES, H, N_FEATURES, DecisionContext, is_duplicate, path_conflicts

SPEAK, SILENT = 1, 0


class Gate:
    name = "gate"

    def decide(self, ctx: DecisionContext, f: np.ndarray) -> bool:
        raise NotImplementedError


class NeverGate(Gate):
    name = "never"

    def decide(self, ctx, f):
        return False


class AlwaysGate(Gate):
    name = "always"

    def decide(self, ctx, f):
        return True


class HeuristicGate(Gate):
    """Speak only if a conflict looks likely AND the teammate does not already know my plan."""

    name = "heuristic"

    def __init__(self, horizon: int = H, near: int = 2):
        self.horizon, self.near = horizon, near

    def decide(self, ctx, f):
        k = ctx.kitchen
        dup = is_duplicate(ctx) and not ctx.mate_knows_task
        cross = bool(path_conflicts(ctx.path, ctx.mate_path_pred, self.horizon)) and not ctx.mate_knows_path
        close = (k.d(ctx.my_pos, ctx.mate_pos) <= self.near
                 and (k.is_corridor(ctx.my_pos) or k.is_corridor(ctx.mate_pos))
                 and not ctx.mate_knows_path and len(ctx.path) > 1)
        return dup or cross or close


class LearnedGate(Gate):
    """Linear approximate Q-function, one weight vector per action: Q(s,a) = w_a . f(s)."""

    name = "learned"

    def __init__(self, n_features: int = N_FEATURES, explore: float = 0.0, seed: int = 0):
        self.w = np.zeros((2, n_features))
        self.explore = explore
        self.rng = np.random.default_rng(seed)

    def q(self, f: np.ndarray) -> np.ndarray:
        return self.w @ f

    def decide(self, ctx, f):
        if self.explore > 0 and self.rng.random() < self.explore:
            return bool(self.rng.random() < 0.5)
        q = self.q(f)
        return bool(q[SPEAK] > q[SILENT])

    def update(self, f: np.ndarray, action: int, target: float, lr: float) -> float:
        err = target - self.w[action] @ f
        self.w[action] += lr * err * f
        return err

    # ---- persistence ----
    def save(self, path: str | Path, meta: dict | None = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "features": FEATURE_NAMES,
            "w_silent": self.w[SILENT].tolist(),
            "w_speak": self.w[SPEAK].tolist(),
            "meta": meta or {},
        }, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "LearnedGate":
        d = json.loads(Path(path).read_text())
        g = cls(len(d["features"]))
        g.w[SILENT] = d["w_silent"]
        g.w[SPEAK] = d["w_speak"]
        return g


def make_gate(name: str, **kw) -> Gate:
    if name == "never":
        return NeverGate()
    if name == "always":
        return AlwaysGate()
    if name == "heuristic":
        return HeuristicGate(**kw)
    if name == "learned":
        return LearnedGate.load(kw["path"])
    raise ValueError(name)


def gate_path(out: Path, layout: str, mode: str, cost: float) -> Path:
    """Where a trained gate for this layout, training mode and message cost is saved."""
    return out / f"{layout}_{mode}_c{cost:g}.json"

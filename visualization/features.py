"""Decision context passed to communication gates, plus the feature vector for the learned gate."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kitchen import Kitchen, Pos
from .tasks import Task, duplicates, held

H = 6  # look-ahead (steps) for path-conflict checks


@dataclass
class DecisionContext:
    kitchen: Kitchen
    state: object
    me: int
    t: int
    is_leader: bool
    task: Task
    task_new: bool
    path: list[Pos]                # my planned positions, path[0] = now
    mate_task_pred: Task | None    # what I think the teammate is doing
    mate_path_pred: list[Pos]      # where I think the teammate will be, [0] = now
    mate_knows_task: bool          # my last message announced my current task
    mate_knows_path: bool          # my last message's path still matches my plan

    @property
    def my_pos(self) -> Pos:
        return self.state.players[self.me].position

    @property
    def mate_pos(self) -> Pos:
        return self.state.players[1 - self.me].position


def _at(path: list[Pos], k: int) -> Pos:
    return path[min(k, len(path) - 1)]


def path_conflicts(mine: list[Pos], theirs: list[Pos], horizon: int = H) -> list[int]:
    """Time offsets k (1..horizon) at which the two paths collide or swap."""
    hits = []
    for k in range(1, horizon + 1):
        a, b = _at(mine, k), _at(theirs, k)
        a0, b0 = _at(mine, k - 1), _at(theirs, k - 1)
        if a == b or (a == b0 and b == a0 and a != a0):
            hits.append(k)
    return hits


def is_duplicate(ctx: DecisionContext) -> bool:
    return duplicates(ctx.kitchen, ctx.state, ctx.task, ctx.mate_task_pred)


FEATURE_NAMES = [
    "bias",
    "dist_to_mate",
    "duplicate",
    "same_kind",
    "path_conflict",
    "conflict_soon",
    "n_conflicts",
    "me_in_corridor",
    "mate_in_corridor",
    "mate_holding",
    "mate_knows_task",
    "mate_knows_path",
    "is_leader",
    "task_new",
    "dup_and_unknown",
    "conflict_and_unknown",
    "soup_ready",
]


def features(ctx: DecisionContext) -> np.ndarray:
    k = ctx.kitchen
    conflicts = path_conflicts(ctx.path, ctx.mate_path_pred)
    dup = float(is_duplicate(ctx))
    conflict = float(bool(conflicts))
    knows_task, knows_path = float(ctx.mate_knows_task), float(ctx.mate_knows_path)
    soup_ready = any(ctx.state.has_object(p) and ctx.state.get_object(p).is_ready for p in k.pots)
    f = [
        1.0,
        min(k.d(ctx.my_pos, ctx.mate_pos), k.max_dist) / k.max_dist,
        dup,
        float(ctx.mate_task_pred is not None and ctx.task.kind == ctx.mate_task_pred.kind),
        conflict,
        (H - conflicts[0] + 1) / H if conflicts else 0.0,
        len(conflicts) / H,
        float(k.is_corridor(ctx.my_pos)),
        float(k.is_corridor(ctx.mate_pos)),
        float(held(ctx.state, 1 - ctx.me) is not None),
        knows_task,
        knows_path,
        float(ctx.is_leader),
        float(ctx.task_new),
        dup * (1 - knows_task),
        conflict * (1 - knows_path),
        float(soup_ready),
    ]
    return np.asarray(f, dtype=np.float64)


N_FEATURES = len(FEATURE_NAMES)

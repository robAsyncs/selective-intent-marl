"""Space-time A* with a reservation table built from the teammate's (known) path.

The teammate's path is a list of positions indexed by time offset:
    teammate_path[0] = teammate's position now, teammate_path[k] = position k steps ahead.
After the last entry the teammate is assumed to stay where it is.
"""
from __future__ import annotations

import heapq
from collections import deque

from .kitchen import DIRECTIONS, STAY, Kitchen, Pos, add

MAX_T = 40  # planning horizon in steps
REST = 2    # steps the teammate is assumed to stay at the end of its announced path (to interact)


def _teammate_at(teammate_path: list[Pos] | None, k: int) -> Pos | None:
    if not teammate_path:
        return None
    return teammate_path[min(k, len(teammate_path) - 1)]


def static_path(kitchen: Kitchen, start: Pos, goals: list[Pos], blocked: set[Pos] = frozenset()) -> list[Pos] | None:
    """Plain BFS shortest path to the nearest goal, optionally avoiding some cells."""
    goals = set(goals)
    if start in goals:
        return [start]
    prev = {start: None}
    dq = deque([start])
    while dq:
        p = dq.popleft()
        for q in kitchen.neighbors(p):
            if q in prev or q in blocked:
                continue
            prev[q] = p
            if q in goals:
                path = [q]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            dq.append(q)
    return None


def spacetime_astar(
    kitchen: Kitchen,
    start: Pos,
    goals: list[Pos],
    teammate_path: list[Pos] | None,
    teammate_horizon: int | None = None,
) -> list[Pos] | None:
    """Shortest collision-free path given the teammate's predicted trajectory.

    teammate_horizon limits how far into the future the teammate reservation is trusted
    (None = trust the whole path, plus REST steps at its final cell).
    Returns positions [start, p1, p2, ...] ending at a goal, or None.
    """
    goals = [g for g in goals if g in kitchen.walkable]
    if not goals:
        return None
    if teammate_horizon is None and teammate_path:
        horizon = len(teammate_path) - 1 + REST
    else:
        horizon = teammate_horizon or 0

    def occupied(k: int) -> Pos | None:
        if teammate_path is None or k > horizon:
            return None
        return _teammate_at(teammate_path, k)

    def h(p: Pos) -> int:
        return min(kitchen.d(p, g) for g in goals)

    goal_set = set(goals)

    start_h = h(start)
    if start_h >= 999:
        return None
    open_heap = [(start_h, 0, start, 0)]
    came = {(start, 0): None}
    tie = 0
    while open_heap:
        _, g_cost, p, k = heapq.heappop(open_heap)
        if p in goal_set and occupied(k + 1) != p:
            node, path = (p, k), []
            while node is not None:
                path.append(node[0])
                node = came[node]
            return path[::-1]
        if k >= MAX_T:
            continue
        for d in DIRECTIONS + (STAY,):
            q = add(p, d)
            if q not in kitchen.walkable:
                continue
            nk = k + 1
            if (q, nk) in came:
                continue
            occ_next, occ_now = occupied(nk), occupied(k)
            if occ_next == q:
                continue  # would end in the teammate's cell
            if occ_now == q and occ_next == p:
                continue  # would swap places with the teammate
            came[(q, nk)] = (p, k)
            tie += 1
            heapq.heappush(open_heap, (nk + h(q), tie, q, nk))
    return None


def plan(kitchen: Kitchen, start: Pos, goals: list[Pos], teammate_path: list[Pos] | None,
         teammate_horizon: int | None = None) -> list[Pos]:
    """Plan with reservations, falling back to a path that ignores the teammate."""
    path = spacetime_astar(kitchen, start, goals, teammate_path, teammate_horizon)
    if path is None:
        path = static_path(kitchen, start, goals)
    return path or [start]

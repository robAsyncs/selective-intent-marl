"""Static layout information: walkable cells, BFS distances, regions, corridors.

Everything here depends only on the layout (terrain), never on the dynamic state,
so it is computed once per layout and shared by all agents and rollouts.
"""
from __future__ import annotations

import contextlib
import io
from collections import deque
from functools import cached_property

Pos = tuple[int, int]

# Overcooked convention: positions are (x, y); NORTH is (0, -1).
NORTH, SOUTH, EAST, WEST = (0, -1), (0, 1), (1, 0), (-1, 0)
DIRECTIONS = (NORTH, SOUTH, EAST, WEST)
STAY = (0, 0)
INTERACT = "interact"
ALL_ACTIONS = (NORTH, SOUTH, EAST, WEST, STAY, INTERACT)
MOTION_ACTIONS = (NORTH, SOUTH, EAST, WEST, STAY)

LAYOUTS = ("cramped_room", "coordination_ring", "forced_coordination", "asymmetric_advantages", "cramped_corridor")


def add(p: Pos, d: Pos) -> Pos:
    return (p[0] + d[0], p[1] + d[1])


def load_mdp(layout: str):
    """Import overcooked-ai lazily and silence its deprecation chatter."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import warnings

        warnings.filterwarnings("ignore")
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

        return OvercookedGridworld.from_layout_name(layout)


class Kitchen:
    """Precomputed static facts about one layout."""

    def __init__(self, layout: str):
        self.layout = layout
        self.mdp = load_mdp(layout)
        self.terrain = self.mdp.terrain_mtx
        self.height = len(self.terrain)
        self.width = len(self.terrain[0])
        self.walkable: frozenset[Pos] = frozenset(self.mdp.get_valid_player_positions())
        tp = self.mdp.terrain_pos_dict
        self.pots: list[Pos] = list(tp.get("P", []))
        self.onion_dispensers: list[Pos] = list(tp.get("O", []))
        self.dish_dispensers: list[Pos] = list(tp.get("D", []))
        self.serving: list[Pos] = list(tp.get("S", []))
        self.counters: list[Pos] = list(tp.get("X", []))
        self.dist = self._all_pairs_bfs()
        self.region_of = self._regions()

    # ---- graph helpers -------------------------------------------------
    def neighbors(self, p: Pos) -> list[Pos]:
        return [q for q in (add(p, d) for d in DIRECTIONS) if q in self.walkable]

    def _bfs(self, src: Pos) -> dict[Pos, int]:
        out = {src: 0}
        dq = deque([src])
        while dq:
            p = dq.popleft()
            for q in self.neighbors(p):
                if q not in out:
                    out[q] = out[p] + 1
                    dq.append(q)
        return out

    def _all_pairs_bfs(self) -> dict[Pos, dict[Pos, int]]:
        return {p: self._bfs(p) for p in self.walkable}

    def _regions(self) -> dict[Pos, int]:
        region, rid = {}, 0
        for p in sorted(self.walkable):
            if p in region:
                continue
            for q in self.dist[p]:
                region[q] = rid
            rid += 1
        return region

    def d(self, a: Pos, b: Pos) -> int:
        """Shortest walking distance; large if unreachable."""
        return self.dist.get(a, {}).get(b, 999)

    @cached_property
    def max_dist(self) -> int:
        return max(max(v.values()) for v in self.dist.values()) or 1

    def is_corridor(self, p: Pos) -> bool:
        """A floor cell with at most two walkable neighbours (a chokepoint)."""
        return p in self.walkable and len(self.neighbors(p)) <= 2

    # ---- object access -------------------------------------------------
    def access_cells(self, target: Pos) -> list[Pos]:
        """Floor cells from which an agent can interact with `target`."""
        return self.neighbors(target) if target not in self.walkable else []

    def region_cells(self, pos: Pos) -> set[Pos]:
        r = self.region_of[pos]
        return {p for p, rr in self.region_of.items() if rr == r}

    def can_access(self, pos: Pos, target: Pos) -> bool:
        r = self.region_of[pos]
        return any(self.region_of[c] == r for c in self.access_cells(target))

    def shared_counters(self, pos_a: Pos, pos_b: Pos) -> list[Pos]:
        """Counters both agents can reach (used for hand-offs between regions)."""
        return [c for c in self.counters if self.can_access(pos_a, c) and self.can_access(pos_b, c)]

    def direction_to(self, frm: Pos, to: Pos) -> Pos:
        return (to[0] - frm[0], to[1] - frm[1])

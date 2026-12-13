"""Thin adapter around overcooked-ai that steps the MDP and logs coordination metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kitchen import ALL_ACTIONS, STAY, Kitchen, Pos

HORIZON = 400


@dataclass
class EpisodeStats:
    reward: float = 0.0          # sparse reward (20 per delivered soup)
    shaped: float = 0.0          # overcooked's built-in shaped reward (pot placement, pickups)
    soups: int = 0
    blocked: int = 0             # agent chose a move into free floor but did not move (collision)
    collisions: int = 0          # timesteps in which at least one agent was blocked
    duplicate_steps: int = 0     # timesteps in which both agents pursued redundant tasks
    messages: int = 0
    messages_by_agent: list = field(default_factory=lambda: [0, 0])

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "messages_by_agent"}
        d["messages_a0"], d["messages_a1"] = self.messages_by_agent
        return d


class OvercookedSim:
    """Holds the dynamic state. Cheap to clone (state deep copy + counters)."""

    def __init__(self, kitchen: Kitchen, horizon: int = HORIZON):
        self.kitchen = kitchen
        self.mdp = kitchen.mdp
        self.horizon = horizon
        self.state = None
        self.stats = EpisodeStats()

    def reset(self, rng: np.random.Generator, random_start: bool = True):
        state = self.mdp.get_standard_start_state()
        if random_start:
            # Each agent starts somewhere in the region of its standard start cell, so
            # layouts with separated regions (Forced Coordination) keep one agent per side.
            from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

            chosen: list[Pos] = []
            for p in self.mdp.start_player_positions:
                cells = sorted(c for c in self.kitchen.region_cells(p) if c not in chosen)
                chosen.append(cells[rng.integers(len(cells))])
            state = OvercookedState.from_player_positions(
                tuple(chosen), bonus_orders=self.mdp.start_bonus_orders,
                all_orders=self.mdp.start_all_orders)
        self.state = state
        self.stats = EpisodeStats()
        return state

    @property
    def t(self) -> int:
        return self.state.timestep

    @property
    def done(self) -> bool:
        return self.state.timestep >= self.horizon

    def intended_position(self, i: int, action) -> Pos:
        p = self.state.players[i]
        if action == STAY or action == "interact":
            return p.position
        new_pos, _ = self.mdp._move_if_direction(p.position, p.orientation, action)
        return new_pos

    def step(self, joint_action) -> tuple[float, float, list[bool]]:
        """Advance one timestep. Returns (sparse, shaped, blocked_flags)."""
        assert all(a in ALL_ACTIONS for a in joint_action)
        intended = [self.intended_position(i, a) for i, a in enumerate(joint_action)]
        self.last_intended = intended
        old = [p.position for p in self.state.players]
        self.state, info = self.mdp.get_state_transition(self.state, joint_action)
        new = [p.position for p in self.state.players]
        blocked = [intended[i] != old[i] and new[i] == old[i] for i in range(2)]
        sparse = float(sum(info["sparse_reward_by_agent"]))
        shaped = float(sum(info["shaped_reward_by_agent"]))
        s = self.stats
        s.reward += sparse
        s.shaped += shaped
        s.soups += int(sum(info["event_infos"]["soup_delivery"]))
        s.blocked += sum(blocked)
        s.collisions += int(any(blocked))
        return sparse, shaped, blocked

    def clone(self) -> "OvercookedSim":
        c = OvercookedSim.__new__(OvercookedSim)
        c.kitchen, c.mdp, c.horizon = self.kitchen, self.mdp, self.horizon
        c.state = self.state.deepcopy()
        c.stats = EpisodeStats(**{k: (list(v) if isinstance(v, list) else v) for k, v in self.stats.__dict__.items()})
        return c

"""Counterfactual labels: what is one message worth?

From the state just before a timestep, clone the whole team twice. In one copy agent i is
forced to speak this step, in the other it is forced to stay silent. Both copies then
roll forward k steps with the same random numbers and the same rollout gates. The label
is the difference in progress, blocked moves and duplicated work between the two copies.

Because messages are remembered by the receiver, the effect of a message persists in the
rollout, and a redundant message (the teammate already knows my plan) gets benefit ~ 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gates import Gate, NeverGate
from .team import Team

K_STEPS = 8
ALPHA = 1.0   # value of one avoided blocked move, in reward units
BETA = 0.5    # value of one avoided duplicate-task step


@dataclass
class Outcome:
    progress: float
    blocked: int
    dup: int


def rollout(team: Team, agent: int, speak: bool, k: int, rollout_gates: tuple[Gate, Gate]):
    c = team.clone()
    c.gates = list(rollout_gates)
    c.record = True
    prog = blocked = dup = 0
    for step in range(k):
        if c.done:
            break
        info = c.step(force={agent: speak} if step == 0 else None)
        prog += info["sparse"] + info["shaped"]
        blocked += info["blocked"]
        dup += info["dup"]
    f = next(d.features for d in c.decisions if d.agent == agent)
    return f, Outcome(prog, blocked, dup)


def benefit(s: Outcome, n: Outcome, alpha: float = ALPHA, beta: float = BETA) -> float:
    return (s.progress - n.progress) + alpha * (n.blocked - s.blocked) + beta * (n.dup - s.dup)


def label(team: Team, agent: int, k: int = K_STEPS, rollout_gates: tuple[Gate, Gate] | None = None,
          alpha: float = ALPHA, beta: float = BETA) -> tuple[np.ndarray, float]:
    """Returns (features of agent's decision this step, benefit of speaking vs silence)."""
    rollout_gates = rollout_gates or (NeverGate(), NeverGate())
    f, out_s = rollout(team, agent, True, k, rollout_gates)
    _, out_n = rollout(team, agent, False, k, rollout_gates)
    return f, benefit(out_s, out_n, alpha, beta)

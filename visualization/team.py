"""Two agents, sequential communication, and the per-timestep loop.

Per timestep (simplified SeqComm):
  0. order: the agent closer to finishing its current task leads (ties alternate)
  1. leader reads its inbox, (re)selects a task, plans an A* path, asks its gate
  2. if it speaks, the follower sees the message *this* step
  3. follower does the same, conditioned on what it knows; its message reaches the
     leader at the leader's next decision (one step later)
  4. both actions are executed simultaneously
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .env_wrapper import OvercookedSim
from .features import H, DecisionContext, features
from .gates import Gate
from .kitchen import ALL_ACTIONS, DIRECTIONS, INTERACT, MOTION_ACTIONS, STAY, Kitchen, Pos
from .planner import plan, static_path
from .tasks import IDLE, Task, duplicates, is_valid, select_task

EPS_NOISE = 0.05   # probability of a random action (source of seed-to-seed variation)
DETOUR_AFTER = 3   # stuck steps before routing around the teammate
RANDOM_AFTER = 5   # stuck steps before taking random steps to break a deadlock


@dataclass
class Intent:
    """A message: my task and my planned positions, path[0] = my position when sent."""
    task: Task
    path: tuple
    sent_t: int


@dataclass
class AgentMemory:
    task: Task | None = None
    plan_len: int = 0
    known_mate_task: Task | None = None
    known_mate_path: Intent | None = None
    last_sent: Intent | None = None
    stuck: int = 0          # consecutive steps I wanted to move but stayed in place
    want_move: bool = False
    inbox: list = field(default_factory=list)


@dataclass
class Decision:
    agent: int
    t: int
    is_leader: bool
    features: np.ndarray
    speak: bool
    task: Task


def _path_from(intent: Intent, t: int, current: Pos) -> list[Pos] | None:
    """The part of a message's path that is still in the future, if consistent with reality."""
    e = t - intent.sent_t
    if e < 0:
        return None
    p = list(intent.path)
    if e >= len(p):
        return [p[-1]] if p[-1] == current else None
    return p[e:] if p[e] == current else None


class Team:
    def __init__(self, kitchen: Kitchen, gates: tuple[Gate, Gate], seed: int = 0,
                 eps_noise: float = EPS_NOISE, horizon: int = 400, random_start: bool = True):
        self.kitchen = kitchen
        self.gates = list(gates)
        self.eps_noise = eps_noise
        self.sim = OvercookedSim(kitchen, horizon)
        self.rng = np.random.default_rng(seed)
        self.sim.reset(self.rng, random_start)
        self.mem = [AgentMemory(), AgentMemory()]
        self.record = False         # store Decision objects (for training)
        self.decisions: list[Decision] = []

    # ---- cloning for counterfactual rollouts -------------------------------
    def clone(self) -> "Team":
        c = Team.__new__(Team)
        c.kitchen, c.gates, c.eps_noise = self.kitchen, list(self.gates), self.eps_noise
        c.sim = self.sim.clone()
        c.rng = copy.deepcopy(self.rng)
        c.mem = copy.deepcopy(self.mem)
        c.record, c.decisions = False, []
        return c

    @property
    def done(self) -> bool:
        return self.sim.done

    @property
    def stats(self):
        return self.sim.stats

    # ---- one agent's decision ---------------------------------------------
    def _decide(self, i: int, is_leader: bool, force: bool | None):
        k, state, t = self.kitchen, self.sim.state, self.sim.t
        m = self.mem[i]
        me, mate = state.players[i].position, state.players[1 - i].position

        # 1. read messages
        fresh = None
        for intent in m.inbox:
            m.known_mate_task = intent.task
            m.known_mate_path = intent
            if intent.sent_t == t:
                fresh = intent
        m.inbox.clear()
        if not is_valid(k, state, 1 - i, m.known_mate_task):
            m.known_mate_task = None
        mate_path = _path_from(m.known_mate_path, t, mate) if m.known_mate_path else None
        if mate_path is None:
            m.known_mate_path = None

        # 2. keep or re-select task (the follower yields to a fresh conflicting message)
        task_new = False
        if not is_valid(k, state, i, m.task) or (fresh and duplicates(k, state, m.task, fresh.task)):
            m.task = select_task(k, state, i, m.known_mate_task)
            task_new = True
        task = m.task

        # 3. plan
        if mate_path is not None:
            tm_path, tm_h = mate_path, None          # trust the announced trajectory
        else:
            tm_path, tm_h = [mate], 1                # only know where the teammate is now
        goals = [c for c in k.access_cells(task.target)] if task.target else []
        goals = [g for g in goals if k.region_of.get(g) == k.region_of[me]]
        if task.kind == "idle" or not goals:
            path = [me]
        else:
            path = plan(k, me, goals, tm_path, tm_h)
            if m.stuck >= DETOUR_AFTER:
                # Waiting isn't working (e.g. head-on in a corridor): route around the teammate.
                detour = static_path(k, me, goals, blocked={mate})
                if detour and len(detour) >= 2:
                    path = detour
        m.plan_len = len(path)
        m.want_move = bool(goals) and me not in goals

        if len(path) >= 2:
            action = k.direction_to(me, path[1])
        elif goals and me in goals:
            facing = state.players[i].orientation
            want = k.direction_to(me, task.target)
            action = INTERACT if facing == want else want  # moving into a counter just turns
        else:
            action = STAY

        # 4. communication gate
        mate_task_pred = m.known_mate_task
        if mate_task_pred is None:
            told = m.last_sent.task if (m.last_sent and m.last_sent.task == task) else None
            mate_task_pred = select_task(k, state, 1 - i, told)
        if mate_path is not None:
            mate_path_pred = mate_path
        elif mate_task_pred.target:
            mgoals = [g for g in k.access_cells(mate_task_pred.target) if k.region_of.get(g) == k.region_of[mate]]
            mate_path_pred = static_path(k, mate, mgoals) or [mate]
        else:
            mate_path_pred = [mate]
        knows_task = bool(m.last_sent and m.last_sent.task == task)
        knows_path = False
        if m.last_sent is not None:
            remembered = _path_from(m.last_sent, t, me)
            knows_path = remembered is not None and remembered[:H + 1] == path[:H + 1]
        ctx = DecisionContext(k, state, i, t, is_leader, task, task_new, path,
                              mate_task_pred, mate_path_pred, knows_task, knows_path)
        f = features(ctx)
        speak = self.gates[i].decide(ctx, f) if force is None else force
        if speak:
            intent = Intent(task, tuple(path), t)
            self.mem[1 - i].inbox.append(intent)
            m.last_sent = intent
            self.sim.stats.messages += 1
            self.sim.stats.messages_by_agent[i] += 1
        if self.record:
            self.decisions.append(Decision(i, t, is_leader, f, speak, task))

        # 5. idle agents step aside if the teammate is right next to them
        if task.kind == "idle" and k.d(me, mate) <= 1:
            action = "yield"
        return action

    # ---- one timestep ------------------------------------------------------
    def step(self, force: dict[int, bool] | None = None) -> dict:
        force = force or {}
        state, t = self.sim.state, self.sim.t
        # Fixed number of random draws per step keeps counterfactual branches aligned.
        u = self.rng.random((2, 4))

        l0, l1 = self.mem[0].plan_len, self.mem[1].plan_len
        leader = 0 if (l0 < l1 or (l0 == l1 and t % 2 == 0)) else 1
        follower = 1 - leader
        actions = [None, None]
        actions[leader] = self._decide(leader, True, force.get(leader))
        actions[follower] = self._decide(follower, False, force.get(follower))

        dup = duplicates(self.kitchen, state, self.mem[0].task, self.mem[1].task)
        self.sim.stats.duplicate_steps += int(dup)

        for i in range(2):
            a = actions[i]
            if a == "yield":
                me, mate = state.players[i].position, state.players[1 - i].position
                free = [q for q in self.kitchen.neighbors(me) if q != mate]
                a = self.kitchen.direction_to(me, free[int(u[i, 3] * len(free))]) if free else STAY
            if self.mem[i].stuck >= RANDOM_AFTER and u[i, 1] < 0.5:
                a = DIRECTIONS[int(u[i, 3] * 4)]
            if u[i, 0] < self.eps_noise:
                a = ALL_ACTIONS[int(u[i, 2] * len(ALL_ACTIONS))]
            actions[i] = a

        before = [p.position for p in state.players]
        sparse, shaped, blocked = self.sim.step(tuple(actions))
        for i in range(2):
            m = self.mem[i]
            moved = self.sim.state.players[i].position != before[i]
            m.stuck = m.stuck + 1 if (m.want_move and not moved) else 0
        return {"sparse": sparse, "shaped": shaped, "blocked": sum(blocked), "dup": int(dup),
                "blocked_by_agent": list(blocked), "intended": [list(p) for p in self.sim.last_intended]}

    def run(self) -> dict:
        while not self.done:
            self.step()
        return self.stats.as_dict()

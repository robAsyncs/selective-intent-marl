"""High-level tasks and the scripted (fixed) task policy.

The policy is the same function in every experimental condition. Communication only
changes one of its inputs: `teammate_task`, the teammate's announced task, or None
when the teammate has not told us anything (UNKNOWN).
"""
from __future__ import annotations

from dataclasses import dataclass

from .kitchen import Kitchen, Pos

ONION, DISH, SOUP = "onion", "dish", "soup"
MAX_ITEMS = 3


@dataclass(frozen=True)
class Task:
    kind: str  # get_onion, get_dish, get_soup, put_onion, start_cook, pickup_soup, deliver, handoff, drop, idle
    target: Pos | None = None

    def __str__(self) -> str:
        return f"{self.kind}@{self.target}" if self.target else self.kind


IDLE = Task("idle")
FETCH_KINDS = {"get_onion": ONION, "get_dish": DISH, "get_soup": SOUP}


# ---- state queries ------------------------------------------------------

def held(state, i: int) -> str | None:
    obj = state.players[i].held_object
    return obj.name if obj is not None else None


def pot_info(state, pot: Pos):
    """Returns (n_items, status) where status in {empty, idle, cooking, ready}."""
    if not state.has_object(pot):
        return 0, "empty"
    soup = state.get_object(pot)
    n = len(soup.ingredients)
    if soup.is_ready:
        return n, "ready"
    if soup.is_cooking:
        return n, "cooking"
    return n, "idle"


def counter_items(kitchen: Kitchen, state, name: str) -> list[Pos]:
    return [p for p, o in state.objects.items() if o.name == name and p in kitchen.counters]


def onion_demand(kitchen: Kitchen, state) -> int:
    """Onions still to be fetched from dispensers to fill all non-cooking pots."""
    need = 0
    for pot in kitchen.pots:
        n, status = pot_info(state, pot)
        if status in ("empty", "idle"):
            need += MAX_ITEMS - n
    supply = sum(held(state, i) == ONION for i in range(len(state.players)))
    supply += len(counter_items(kitchen, state, ONION))
    return need - supply


def dish_demand(kitchen: Kitchen, state) -> int:
    """Dishes still needed for soups that are cooking, ready, or full and waiting."""
    need = 0
    for pot in kitchen.pots:
        n, status = pot_info(state, pot)
        if status in ("cooking", "ready") or (status == "idle" and n == MAX_ITEMS):
            need += 1
    supply = sum(held(state, i) == DISH for i in range(len(state.players)))
    supply += len(counter_items(kitchen, state, DISH))
    return need - supply


def is_dispenser(kitchen: Kitchen, p: Pos | None) -> bool:
    return p in kitchen.onion_dispensers or p in kitchen.dish_dispensers


# ---- duplication -------------------------------------------------------

def duplicates(kitchen: Kitchen, state, a: Task | None, b: Task | None) -> bool:
    """Do two tasks waste effort if pursued at the same time?"""
    if a is None or b is None or a.kind != b.kind or a.kind in ("idle", "deliver", "drop", "handoff"):
        return False
    if a.kind in ("start_cook", "pickup_soup", "get_soup"):
        return a.target == b.target
    if a.kind == "put_onion":
        n, _ = pot_info(state, a.target)
        return a.target == b.target and MAX_ITEMS - n < 2
    if a.kind in ("get_onion", "get_dish"):
        if not (is_dispenser(kitchen, a.target) and is_dispenser(kitchen, b.target)):
            return a.target == b.target  # both grabbing the same counter item
        demand = onion_demand(kitchen, state) if a.kind == "get_onion" else dish_demand(kitchen, state)
        return demand < 2
    return False


# ---- validity of a committed task ----------------------------------------

def is_valid(kitchen: Kitchen, state, i: int, task: Task | None) -> bool:
    if task is None or task.kind == "idle":
        return False
    h = held(state, i)
    k, t = task.kind, task.target
    if k in FETCH_KINDS:
        if h is not None:
            return False
        if t in kitchen.counters:
            obj = state.objects.get(t)
            if obj is None or obj.name != FETCH_KINDS[k]:
                return False
        if k == "get_onion":
            return onion_demand(kitchen, state) > 0 or t in kitchen.counters
        if k == "get_dish":
            return dish_demand(kitchen, state) > 0 or t in kitchen.counters
        return True
    if k == "put_onion":
        n, status = pot_info(state, t)
        return h == ONION and status in ("empty", "idle") and n < MAX_ITEMS
    if k == "start_cook":
        n, status = pot_info(state, t)
        return h is None and status == "idle" and n == MAX_ITEMS
    if k == "pickup_soup":
        return h == DISH and state.has_object(t)
    if k == "deliver":
        return h == SOUP
    if k in ("handoff", "drop"):
        return h is not None and not state.has_object(t)
    return False


# ---- the scripted task policy --------------------------------------------

def _closest(kitchen: Kitchen, pos: Pos, targets: list[Pos]) -> Pos | None:
    best, best_d = None, 999
    for t in targets:
        d = min((kitchen.d(pos, c) for c in kitchen.access_cells(t)), default=999)
        if d < best_d:
            best, best_d = t, d
    return best


def select_task(kitchen: Kitchen, state, i: int, teammate_task: Task | None) -> Task:
    """Priority-ordered greedy policy. `teammate_task` is None when unknown."""
    me = state.players[i].position
    mate = state.players[1 - i].position
    h = held(state, i)
    acc = lambda t: kitchen.can_access(me, t)  # noqa: E731
    pots = [p for p in kitchen.pots if acc(p)]
    claimed = {teammate_task.target} if teammate_task and teammate_task.target else set()
    tk = teammate_task.kind if teammate_task else None
    mate_reaches_pot = any(kitchen.can_access(mate, p) for p in kitchen.pots)

    def handoff_or_drop(kind: str) -> Task:
        free = [c for c in kitchen.shared_counters(me, mate) if not state.has_object(c) and c not in claimed]
        if kind == "handoff" and free:
            return Task("handoff", _closest(kitchen, me, free))
        free = [c for c in kitchen.counters if acc(c) and not state.has_object(c) and c not in claimed]
        return Task("drop", _closest(kitchen, me, free)) if free else IDLE

    # --- holding something ---
    if h == SOUP:
        serve = [s for s in kitchen.serving if acc(s)]
        return Task("deliver", _closest(kitchen, me, serve)) if serve else handoff_or_drop("handoff")

    if h == ONION:
        if not pots:
            return handoff_or_drop("handoff")
        open_pots = []
        for p in pots:
            n, status = pot_info(state, p)
            slots = MAX_ITEMS - n - (1 if tk == "put_onion" and p in claimed else 0)
            if status in ("empty", "idle") and slots > 0:
                open_pots.append((-n, kitchen.d(me, kitchen.access_cells(p)[0]), p))
        return Task("put_onion", min(open_pots)[2]) if open_pots else handoff_or_drop("drop")

    if h == DISH:
        if not pots:
            return handoff_or_drop("handoff")
        ranked = []
        for p in pots:
            if tk == "pickup_soup" and p in claimed:
                continue
            n, status = pot_info(state, p)
            if n == 0:
                continue
            soup = state.get_object(p)
            remaining = 0 if status == "ready" else (soup.cook_time_remaining if status == "cooking" else 99 - n)
            ranked.append((remaining, p))
        return Task("pickup_soup", min(ranked)[1]) if ranked else handoff_or_drop("drop")

    if h is not None:
        return handoff_or_drop("drop")

    # --- empty hands ---
    if any(acc(s) for s in kitchen.serving):
        soups = [c for c in counter_items(kitchen, state, SOUP) if acc(c) and c not in claimed]
        if soups:
            return Task("get_soup", _closest(kitchen, me, soups))

    for p in pots:
        n, status = pot_info(state, p)
        if status == "idle" and n == MAX_ITEMS and not (tk == "start_cook" and p in claimed):
            return Task("start_cook", p)

    can_use_items = bool(pots) or bool(kitchen.shared_counters(me, mate)) and mate_reaches_pot

    def fetch(kind: str, name: str, dispensers: list[Pos], demand: int) -> Task | None:
        on_counter = [c for c in counter_items(kitchen, state, name) if acc(c) and c not in claimed]
        # Pick up loose items from counters only if a pot we can reach needs them
        # (this is how the pot side of Forced Coordination receives hand-offs).
        if name == ONION:
            useful = any(pot_info(state, p)[1] in ("empty", "idle") and pot_info(state, p)[0] < MAX_ITEMS for p in pots)
        else:
            useful = any(pot_info(state, p)[0] > 0 for p in pots)
        if on_counter and useful:
            return Task(kind, _closest(kitchen, me, on_counter))
        if tk == kind and is_dispenser(kitchen, teammate_task.target):
            demand -= 1
        disp = [d for d in dispensers if acc(d)]
        if demand > 0 and disp and can_use_items:
            return Task(kind, _closest(kitchen, me, disp))
        return None

    soup_coming = any(pot_info(state, p)[1] in ("cooking", "ready") for p in kitchen.pots)
    order = [("get_dish", DISH, kitchen.dish_dispensers, dish_demand(kitchen, state)),
             ("get_onion", ONION, kitchen.onion_dispensers, onion_demand(kitchen, state))]
    if not soup_coming:
        order.reverse()
    for kind, name, disp, demand in order:
        t = fetch(kind, name, disp, demand)
        if t is not None:
            return t
    return IDLE

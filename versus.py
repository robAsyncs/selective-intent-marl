"""2v2 eavesdropping: does an overheard intention cost the sending team soups?

Two teams of two share a kitchen ([layouts/versus.layout](layouts/versus.layout)).
Team A (players 0 and 1) works the top half and team B (players 2 and 3) the
bottom half. Each half has its own onion dispenser, dish dispenser and serving
window. The two pots sit in the counter between the halves, so both teams can
use them and whoever plates a soup can deliver it.

Team A runs the usual sender/receiver tick with a send gate. Team B runs the
same scripted controller, never sends, and follows one fixed rule: when it
overhears a ``plate_soup`` or ``start_soup`` intent for a pot one of its
agents can reach within the announcer's steps plus ``SNIPE_SLACK``, that
agent fetches a dish (if it has none) and plates that soup first. Each
message is overheard with probability ``leak_rate``.

Order of a tick: team A's sender decides, the gate decides, team A's receiver
decides; the leak is drawn; team B reacts and decides; then all four actions
are applied together. The simulator applies interacts in player order, so
when both teams interact with the same pot on one tick a seeded coin picks
which team's interacts go through and the other team's become STAY.
"""

import argparse
import ast
import json
from dataclasses import asdict, dataclass
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
from random import Random
from statistics import mean

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from experiments import HELD_OUT_SEEDS, compare_metric, iqm, summarize
from pilot import HORIZON, Controller, Intent, always_send, silent

LAYOUT_PATH = Path(__file__).with_name("layouts") / "versus.layout"
# Team A sends. Gates see sender 0 or 1, so their default ``1 - sender``
# teammate is correct. Team B never sends.
TEAM = (0, 1)
OPPONENTS = (2, 3)
PLAYERS = TEAM + OPPONENTS
# Every pair that can collide, in a fixed order for the recovery draws.
PAIRS = tuple(combinations(PLAYERS, 2))
LEAK_RATES = (0.0, 0.25, 0.5, 1.0)
# Extra steps an opponent may need, beyond the announcer's, and still snipe.
SNIPE_SLACK = 2
SNIPE_TASKS = frozenset({"plate_soup", "start_soup"})
# Pot states in which a snipe can still pay off.
SNIPEABLE_POTS = ("3_items", "cooking", "ready")
# GO when full eavesdropping costs at least this share of what talking gains.
GO_SHARE_OF_BENEFIT = 0.5


def load_layout(path=LAYOUT_PATH):
    """Build the 4-player kitchen from a .layout file outside the package."""
    params = ast.literal_eval(path.read_text(encoding="utf-8"))
    grid = [row.strip() for row in params.pop("grid").split("\n")]
    params["layout_name"] = path.stem
    return OvercookedGridworld.from_grid(grid, params)


def teammate_of(index):
    """0 <-> 1 and 2 <-> 3."""
    return index ^ 1


@dataclass
class VersusMetrics:
    """Per-episode totals. "Own" is team A, the team that sends."""

    own_return: int = 0
    own_orders: int = 0
    opponent_return: int = 0
    opponent_orders: int = 0
    messages_sent: int = 0
    # Messages team B overheard, of any task.
    messages_overheard: int = 0
    # Overheard messages that started a snipe.
    snipes: int = 0
    # Soups a sniping opponent plated from the pot it was told about.
    soups_stolen: int = 0
    # Team A's floor moves canceled by a collision (see resolve_collisions).
    blocked_moves: int = 0
    duplicate_commitments: int = 0


def resolve_collisions(old_positions, attempted):
    """Cancel only the moves of players that collide.

    The simulator cancels every player's move when any pair collides. With
    four players that couples the two teams: on a mirrored layout one team's
    collision cancels the other's back-off step and the reverse, forever.
    Here a pair collides when both players end on the same tile or swap
    tiles, the simulator's own test. Colliding players stay put, which can
    make a player moving onto their tile collide in turn, so the check
    repeats until nothing changes. With two players this is the simulator's
    rule. Returns the final positions and the colliding pairs.
    """
    final = list(attempted)
    pairs = set()
    changed = True
    while changed:
        changed = False
        for i, j in PAIRS:
            if final[i] == final[j] or (
                final[i] == old_positions[j] and final[j] == old_positions[i]
            ):
                pairs.add((i, j))
                for k in (i, j):
                    if final[k] != old_positions[k]:
                        final[k] = old_positions[k]
                        changed = True
    return tuple(final), sorted(pairs)


def contested_pots(controller, state, actions):
    """Pots that players from both teams INTERACT with on the same tick.

    The simulator resolves interacts in player order, so team A (players 0
    and 1) would always plate a contested soup first.
    """
    pots = set(controller.mdp.get_pot_locations())
    touched = {}
    for index, (player, action) in enumerate(zip(state.players, actions)):
        if action == Action.INTERACT:
            tile = Action.move_in_direction(player.position, player.orientation)
            if tile in pots:
                touched.setdefault(tile, set()).add(index in TEAM)
    return {pot for pot, teams in touched.items() if len(teams) == 2}


def route_steps(controller, player, target):
    """Shortest steps to interact with ``target``, ignoring other players."""
    route = controller.route(
        player.position, player.orientation, target, None, Controller.ROUTE_DIRECTIONS
    )
    return None if route is None else route[0]


def snipe_target(controller, state, announcer, message):
    """The pot an overheard message points at, or None if it is not snipeable."""
    if message is None or message.task not in SNIPE_TASKS:
        return None
    return message.target


def choose_sniper(controller, state, announcer, message, sniping, slack=SNIPE_SLACK):
    """Return the opponent that reacts to an overheard message, or None.

    The message must announce ``plate_soup`` or ``start_soup`` at a pot no
    opponent is already sniping. An opponent is eligible if it is not already
    sniping, holds nothing or a dish, and can reach the pot within the
    announcer's steps plus ``slack``. The nearest eligible opponent reacts,
    the lower index on ties.
    """
    pot = snipe_target(controller, state, announcer, message)
    if pot is None or pot in sniping.values():
        return None
    announcer_steps = route_steps(controller, state.players[announcer], pot)
    if announcer_steps is None:
        return None
    best = None
    for index in OPPONENTS:
        player = state.players[index]
        if index in sniping or (
            player.has_object() and player.get_object().name != "dish"
        ):
            continue
        steps = route_steps(controller, player, pot)
        if steps is None or steps > announcer_steps + slack:
            continue
        if best is None or steps < best[0]:
            best = (steps, index)
    return None if best is None else best[1]


def snipe_live(controller, state, pot):
    """True while the pot holds a soup that someone could still plate."""
    pots = controller.mdp.get_pot_states(state)
    return any(pot in pots[key] for key in SNIPEABLE_POTS)


def snipe_decision(controller, state, index, directions, pot):
    """Fetch a dish, then plate ``pot``. Returns (intent, action) or None."""
    player = state.players[index]
    if player.has_object():
        intents = [Intent("plate_soup", pot)]
    else:
        intents = [
            Intent("fetch_dish", tile)
            for tile in controller.mdp.get_dish_dispenser_locations()
        ]
    best = None
    for intent in intents:
        route = controller.route(
            player.position, player.orientation, intent.target, None, directions
        )
        if route is not None and (best is None or route[0] < best[0]):
            best = (route[0], intent, route[1])
    if best is None:
        return None
    _, intent, action = best
    # Wait at the pot until the soup is ready, as the controller does.
    if (
        intent.task == "plate_soup"
        and action == Action.INTERACT
        and not state.get_object(pot).is_ready
    ):
        action = Action.STAY
    return intent, action


def step_aside(controller, state, index, back_off):
    """The controller's back-off step, for a sniping opponent."""
    position = state.players[index].position
    for direction in back_off:
        if Action.move_in_direction(position, direction) in controller.floor:
            return None, direction
    return None


def run_versus_episode(
    controller,
    seed,
    send_policy,
    leak_rate,
    *,
    slack=SNIPE_SLACK,
    horizon=HORIZON,
    observe_tick=None,
):
    """Run one 2v2 episode and return its ``VersusMetrics``.

    Simulator randomness (start orientations, route tie-breaking, collision
    recovery) comes from ``seed`` and is drawn the same way every tick
    whatever the gate does. Leaks come from a separate stream that draws once
    per tick, so for a given seed the leaked ticks at a lower rate are a
    subset of those at a higher rate, and runs differing only in the gate or
    the rate stay identical until their actions diverge.
    """
    rng = Random(seed)
    leak_rng = Random(f"leak:{seed}")
    mdp = controller.mdp
    directions = tuple(
        tuple(rng.sample(list(Direction.ALL_DIRECTIONS), 4)) for _ in PLAYERS
    )
    state = mdp.get_standard_start_state()
    for player, order in zip(state.players, directions):
        player.update_pos_and_or(player.position, order[0])

    metrics = VersusMetrics()
    # Sniping opponent -> pot it was told about.
    sniping = {}
    collided = []
    for tick in range(horizon):
        parity = (seed + tick) % 2
        sender, opponent_sender = TEAM[parity], OPPONENTS[parity]
        receiver = teammate_of(sender)
        # One coin per pair and one back-off order per player, drawn every
        # tick. A pair that collided last tick sends one member aside.
        coins = [rng.randrange(2) for _ in PAIRS]
        back_off_orders = [rng.sample(list(Direction.ALL_DIRECTIONS), 4) for _ in PLAYERS]
        # Which team wins a pot both teams interact with this tick.
        team_a_wins_contest = rng.randrange(2) == 0
        backing_off = {
            pair[coins[PAIRS.index(pair)]] for pair in collided
        }
        occupied = [player.position for player in state.players]

        def back_off(index):
            if index not in backing_off:
                return ()
            # Never step onto another player's tile. decide() checks only the
            # teammate.
            return [
                direction
                for direction in back_off_orders[index]
                if Action.move_in_direction(occupied[index], direction)
                not in occupied[:index] + occupied[index + 1 :]
            ]

        intents = [None] * len(PLAYERS)
        actions = [None] * len(PLAYERS)
        intents[sender], actions[sender] = controller.decide(
            state, sender, directions[sender], back_off=back_off(sender), teammate=receiver
        )
        send = send_policy(controller, state, sender, intents[sender])
        message = (intents[sender] or Intent("idle", None)) if send else None
        intents[receiver], actions[receiver] = controller.decide(
            state,
            receiver,
            directions[receiver],
            message=message,
            back_off=back_off(receiver),
            teammate=sender,
        )
        metrics.messages_sent += message is not None
        metrics.duplicate_commitments += (
            intents[sender] is not None and intents[sender].conflicts_with(intents[receiver])
        )

        leaked = leak_rng.random() < leak_rate and message is not None
        metrics.messages_overheard += leaked
        sniping = {
            index: pot for index, pot in sniping.items() if snipe_live(controller, state, pot)
        }
        if leaked:
            sniper = choose_sniper(controller, state, sender, message, sniping, slack)
            if sniper is not None:
                sniping[sniper] = snipe_target(controller, state, sender, message)
                metrics.snipes += 1

        for index in (opponent_sender, teammate_of(opponent_sender)):
            decision = None
            if index in sniping:
                decision = step_aside(
                    controller, state, index, back_off(index)
                ) or snipe_decision(
                    controller, state, index, directions[index], sniping[index]
                )
                if decision is None:
                    del sniping[index]
            if decision is None:
                decision = controller.decide(
                    state,
                    index,
                    directions[index],
                    back_off=back_off(index),
                    teammate=teammate_of(index),
                )
            intents[index], actions[index] = decision

        # A seeded coin, not player order, settles a pot both teams interact
        # with. The losing team's interacts there become STAY.
        for pot in contested_pots(controller, state, actions):
            for index in OPPONENTS if team_a_wins_contest else TEAM:
                player = state.players[index]
                if (
                    actions[index] == Action.INTERACT
                    and Action.move_in_direction(player.position, player.orientation) == pot
                ):
                    actions[index] = Action.STAY

        old_positions = tuple(occupied)
        attempted = tuple(
            controller.attempted_position(player, action)
            for player, action in zip(state.players, actions)
        )
        final_positions, collided = resolve_collisions(old_positions, attempted)
        held = [
            index
            for index in PLAYERS
            if attempted[index] != old_positions[index]
            and final_positions[index] == old_positions[index]
        ]
        # Held players STAY in the simulator, so no collision remains, then
        # turn toward their attempted move as the simulator would have.
        step = [Action.STAY if index in held else action for index, action in enumerate(actions)]
        next_state, info = mdp.get_state_transition(state, tuple(step))
        for index in held:
            next_state.players[index].update_pos_and_or(
                old_positions[index], actions[index]
            )
        assert next_state.player_positions == final_positions
        metrics.blocked_moves += sum(index in held for index in TEAM)
        rewards = info["sparse_reward_by_agent"]
        deliveries = info["event_infos"]["soup_delivery"]
        metrics.own_return += sum(rewards[i] for i in TEAM)
        metrics.opponent_return += sum(rewards[i] for i in OPPONENTS)
        metrics.own_orders += sum(deliveries[i] for i in TEAM)
        metrics.opponent_orders += sum(deliveries[i] for i in OPPONENTS)

        stolen = []
        for index, pot in list(sniping.items()):
            before, after = state.players[index], next_state.players[index]
            if (
                before.has_object()
                and before.get_object().name == "dish"
                and after.has_object()
                and after.get_object().name == "soup"
            ):
                stolen.append(pot)
                metrics.soups_stolen += 1
                del sniping[index]

        if observe_tick is not None:
            observe_tick(
                {
                    "tick": tick,
                    "state": state,
                    "intents": tuple(intents),
                    "actions": tuple(actions),
                    "message": message,
                    "leaked": leaked,
                    "sniping": dict(sniping),
                    "stolen": stolen,
                    "rewards": tuple(rewards),
                    "collided": collided,
                }
            )
        state = next_state
    return metrics


CONDITIONS = {"silent": (silent, 0.0)} | {
    f"always_send_p{rate:g}": (always_send, rate) for rate in LEAK_RATES
}


def _run_seed(seed):
    controller = _controller()
    return {
        name: {"seed": seed, **asdict(run_versus_episode(controller, seed, policy, rate))}
        for name, (policy, rate) in CONDITIONS.items()
    }


_CONTROLLER = None


def _controller():
    # One controller per process keeps the route cache warm across seeds.
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = Controller(load_layout())
    return _CONTROLLER


def overheard_share(condition):
    """Overheard messages over messages sent, pooled over episodes."""
    sent = sum(episode["messages_sent"] for episode in condition["episodes"])
    heard = sum(episode["messages_overheard"] for episode in condition["episodes"])
    return heard / sent if sent else None


def summarize_condition(episodes):
    metrics = [key for key in episodes[0] if key != "seed"]
    return {
        "means": {m: mean(e[m] for e in episodes) for m in metrics},
        "iqms": {m: iqm(e[m] for e in episodes) for m in metrics},
        "episodes": episodes,
    }


REPORTED_METRICS = ("own_return", "opponent_return", "own_orders", "soups_stolen")


def run_versus(seeds=HELD_OUT_SEEDS, workers=1):
    seeds = list(seeds)
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(_run_seed, seeds, chunksize=4)
    else:
        rows = [_run_seed(seed) for seed in seeds]
    conditions = {
        name: summarize_condition([row[name] for row in rows]) for name in CONDITIONS
    }
    for condition in conditions.values():
        condition["overheard_share"] = overheard_share(condition)
        condition["own_return"] = summarize(
            {e["seed"]: e["own_return"] for e in condition["episodes"]}
        )

    comparisons = {}
    pairs = [("always_send_p1", "always_send_p0")] + [
        (f"always_send_p{rate:g}", "silent") for rate in LEAK_RATES
    ] + [(f"always_send_p{rate:g}", "always_send_p0") for rate in LEAK_RATES[1:-1]]
    for trial, baseline in pairs:
        comparisons[f"{trial} - {baseline}"] = {
            metric: compare_metric(conditions[trial], conditions[baseline], metric)
            for metric in REPORTED_METRICS
        }
    headline = comparisons["always_send_p1 - always_send_p0"]["own_return"]
    benefit = comparisons["always_send_p0 - silent"]["own_return"]
    return {
        "layout": LAYOUT_PATH.name,
        "horizon": HORIZON,
        "snipe_slack": SNIPE_SLACK,
        "seeds": [seeds[0], seeds[-1]],
        "go_no_go": {
            "rule": (
                "GO if the leak cost (always-send p = 1 minus p = 0, IQM own "
                f"reward) is at least {GO_SHARE_OF_BENEFIT:g} of the benefit of "
                "talking (always-send p = 0 minus silent) and its paired "
                "bootstrap 95% interval excludes zero"
            ),
            "own_return_difference": headline,
            "benefit_of_talking": benefit,
            "go": go_decision(headline, benefit),
        },
        "comparisons": comparisons,
        "conditions": conditions,
    }


def go_decision(leak, benefit, share=GO_SHARE_OF_BENEFIT):
    """GO when the leak costs at least ``share`` of the benefit of talking.

    ``leak`` is the p = 1 minus p = 0 comparison and ``benefit`` the p = 0
    minus silent comparison, both from compare_paired. The leak's interval
    must exclude zero.
    """
    low, high = leak["iqm_difference_95_percent_interval"]
    excludes_zero = high < 0 or low > 0
    return excludes_zero and -leak["iqm_difference"] >= share * benefit["iqm_difference"]


def print_trace(seed, policy_name, leak_rate, first, last, slack=SNIPE_SLACK):
    """Print one line per tick: positions, held items, intents, leaks, snipes."""
    policy = {"silent": silent, "always_send": always_send}[policy_name]
    held = {None: "-", "onion": "o", "dish": "d", "soup": "S"}

    def show(record):
        if not first <= record["tick"] <= last:
            return
        state = record["state"]
        players = " ".join(
            f"{i}{p.position}{held[p.get_object().name if p.has_object() else None]}"
            f":{record['intents'][i].task if record['intents'][i] else '.'}"
            for i, p in enumerate(state.players)
        )
        pots = {
            pot: (
                "ready" if obj.is_ready else f"cook{obj.cook_time_remaining}"
                if obj.is_cooking else f"{len(obj.ingredients)}"
            )
            for pot, obj in state.objects.items()
            if obj.name == "soup" and pot in controller.mdp.get_pot_locations()
        }
        notes = []
        if record["leaked"]:
            notes.append(f"LEAK {record['message'].task}")
        if record["sniping"]:
            notes.append(f"snipe {record['sniping']}")
        if record["stolen"]:
            notes.append(f"STOLE {record['stolen']}")
        if record["collided"]:
            notes.append(f"collide {record['collided']}")
        if any(record["rewards"]):
            notes.append(f"reward {record['rewards']}")
        print(f"{record['tick']:3d} {players} pots={pots} {' '.join(notes)}")

    controller = _controller()
    metrics = run_versus_episode(
        controller, seed, policy, leak_rate, slack=slack, observe_tick=show
    )
    print(asdict(metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--trace", type=int, metavar="SEED", help="Print one episode instead."
    )
    parser.add_argument("--policy", choices=("silent", "always_send"), default="always_send")
    parser.add_argument("--leak", type=float, default=1.0)
    parser.add_argument("--ticks", type=int, nargs=2, default=(0, HORIZON - 1))
    args = parser.parse_args()
    if args.trace is not None:
        print_trace(args.trace, args.policy, args.leak, *args.ticks)
        return
    output = json.dumps(run_versus(workers=args.workers), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

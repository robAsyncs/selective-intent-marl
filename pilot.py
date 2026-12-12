"""Compare silent and always-send scripted agents in two Overcooked layouts."""

import argparse
import ast
import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState

LAYOUTS = ("cramped_room", "coordination_ring")
# Custom kitchens stored in layouts/ and built with OvercookedGridworld.from_grid.
LAYOUT_DIR = Path(__file__).resolve().parent / "layouts"
# Kitchens whose controller cooks tomato soups as well as onion soups. Every
# other layout keeps the onion-only controller, including Cramped Corridor,
# whose tomato dispensers the committed results ignore.
TWO_RECIPE_LAYOUTS = ("two_recipe",)
# Control for the two-recipe kitchen: the same geometry with a second onion
# crate where the tomatoes were and onion orders only, so a carried onion
# always fits an open pot and intent is easier to infer.
CONTROL_LAYOUTS = ("one_recipe",)
# Custom kitchens draw per-seed start tiles and use PRIMARY_SCRIPT.
CUSTOM_KITCHENS = TWO_RECIPE_LAYOUTS + CONTROL_LAYOUTS
# Primary script for the custom kitchens. With the original script (both
# options off), an agent that gives way at an empty pot often has no other
# pot that takes its ingredient and nowhere to put it, so it stands still;
# there always-send gained +16.40 IQM over silence, short of the +20 go/no-go
# bar (see two-recipe-results.json). The bundled layouts keep the original.
PRIMARY_SCRIPT = {"set_down": True, "fetch_limit": True}
# Ingredients the controller fetches and cooks, by default and in two-recipe
# kitchens. Every order is three of one ingredient.
ONION_ONLY = ("onion",)
TWO_RECIPES = ("onion", "tomato")
# Ticks per episode. Both agents act once per tick.
HORIZON = 400
# Paired seeds for the silent vs always-send pilot.
SCENARIOS = 24
# Tasks whose target only one agent can usefully claim at a time, so two
# agents choosing the same target duplicate work. "add_onion" is left out:
# both agents can add onions to a pot with room for more than one.
EXCLUSIVE_TASKS = {
    "fetch_onion",
    "fetch_tomato",
    "fetch_dish",
    "start_soup",
    "plate_soup",
    "finish_filling",
    # Counter handoffs (split kitchens such as Forced Coordination). One
    # counter tile holds one object, so only one agent can drop onto or pick
    # up from it.
    "drop_onion",
    "drop_tomato",
    "drop_dish",
    "pickup_onion",
    "pickup_tomato",
    "pickup_dish",
    # Setting a spare item down on a counter (Controller set_down option).
    "set_down_onion",
    "set_down_tomato",
    "set_down_dish",
}
# Items an agent can carry to a pot or set down. Tomatoes only appear in
# two-recipe kitchens.
INGREDIENTS = ("onion", "tomato")
CARRIED_ITEMS = ("onion", "tomato", "dish")
# What a watching receiver can see of its teammate (Controller observe_level),
# from most to least.
OBSERVE_LEVELS = ("full", "hidden_item", "view", "blind")
# Recipe of a predicted addition whose ingredient the watcher cannot see. It
# differs from every real recipe, so it conflicts with any addition.
UNKNOWN_RECIPE = "unknown"


@dataclass(frozen=True)
class Intent:
    """A private plan: a task name and the kitchen tile it interacts with."""

    task: str
    target: tuple[int, int] | None
    # The ingredient an agent is adding to a pot, in two-recipe kitchens.
    # None for every other task and in onion-only kitchens.
    recipe: str | None = None

    def conflicts_with(self, other: "Intent | None") -> bool:
        """True when both intents claim the same tile and cannot both succeed.

        Two exclusive tasks on the same tile conflict. So do two agents adding
        different ingredients to the same pot, which would mix a soup no order
        accepts. Two agents adding the same ingredient do not conflict.
        """
        if other is None or self.target != other.target:
            return False
        if self.task in EXCLUSIVE_TASKS and other.task in EXCLUSIVE_TASKS:
            return True
        return (
            self.recipe is not None
            and other.recipe is not None
            and self.recipe != other.recipe
        )

    def to_dict(self):
        """JSON form for traces. Omits the recipe when it is None, so
        onion-only traces keep their committed format."""
        record = asdict(self)
        if record["recipe"] is None:
            del record["recipe"]
        return record


@dataclass
class Metrics:
    """Per-episode totals reported for every condition."""

    # Sum of both agents' sparse rewards (20 per delivered soup).
    team_return: int = 0
    completed_orders: int = 0
    messages_sent: int = 0
    blocked_moves: int = 0
    duplicate_commitments: int = 0


@dataclass
class RecipeMetrics(Metrics):
    """Metrics for two-recipe kitchens, where a pot can mix ingredients.

    Onion-only kitchens keep ``Metrics``, so their results files are unchanged.
    """

    # Soups that started cooking with a recipe no order accepts. Delivering
    # one pays 0, and completed_orders does not count it.
    ruined_soups: int = 0
    # Ingredients cooked into ruined soups.
    wasted_ingredients: int = 0


@dataclass
class KitchenMetrics(RecipeMetrics):
    """Metrics for controllers with the observe or private_choice options.

    Other controllers keep Metrics or RecipeMetrics, so their results files
    are unchanged. Onion-only kitchens report 0 ruined soups.
    """

    # Receiver decisions made with a prediction of the teammate's intent in
    # place of a message (observe option), and how many of those predictions
    # differed from the intent the teammate actually chose that tick.
    predictions: int = 0
    wrong_predictions: int = 0


@dataclass
class ObservationMetrics(KitchenMetrics):
    """Metrics for a watcher with an explicit observe_level.

    A conflict tick is a prediction tick on which the sender's actual intent
    conflicts with what the receiver would choose with no information (see
    Intent.conflicts_with). On those ticks the watcher misses the conflict
    when its prediction does not conflict with that choice, so it cannot
    give way. Exact mismatches are counted too.
    """

    conflict_ticks: int = 0
    missed_conflicts: int = 0
    conflict_wrong_predictions: int = 0

    def record_conflict(self, sender_intent, prediction, uninformed):
        """Count a prediction tick against the receiver's uninformed choice."""
        if uninformed is not None and uninformed.conflicts_with(sender_intent):
            self.conflict_ticks += 1
            self.missed_conflicts += not uninformed.conflicts_with(prediction)
            self.conflict_wrong_predictions += prediction != sender_intent


@dataclass(frozen=True)
class Tick:
    """One tick as seen by ``run_episode``'s ``observe_tick`` callback."""

    # State before both actions were applied.
    state: OvercookedState
    sender: int
    # Each player's private intent this tick, indexed by player. None while
    # stepping aside after a collision or when no task is available.
    intents: tuple[Intent | None, Intent | None]
    # The sender's announced intent, or None if the gate stayed silent.
    message: Intent | None
    # Per player, the floor tile a collision stopped them entering, or None.
    blocked: tuple[tuple[int, int] | None, tuple[int, int] | None]
    duplicate: bool
    reward: int


def load_layout(name):
    """Build a kitchen by name: a custom grid in layouts/ or a bundled layout.

    Custom layouts use the bundled .layout format and are built with
    OvercookedGridworld.from_grid.
    """
    path = LAYOUT_DIR / f"{name}.layout"
    if not path.exists():
        return OvercookedGridworld.from_layout_name(name)
    params = ast.literal_eval(path.read_text(encoding="utf-8"))
    grid = [row.strip() for row in params.pop("grid").split("\n")]
    params["layout_name"] = name
    return OvercookedGridworld.from_grid(grid, params)


def make_controller(layout, **options):
    """Controller for a layout by name.

    Custom kitchens draw per-seed start tiles, so the race for an empty pot
    does not replay the same opening on every seed, and use PRIMARY_SCRIPT.
    Two-recipe kitchens also cook tomatoes. ``options`` can override any of
    these.

    Building a kitchen rewrites the simulator's class-level recipe values and
    cook times, so run a kitchen's episodes before building the next one.
    """
    if layout in CUSTOM_KITCHENS:
        options = {
            "ingredients": TWO_RECIPES if layout in TWO_RECIPE_LAYOUTS else ONION_ONLY,
            "random_starts": True,
            **PRIMARY_SCRIPT,
            **options,
        }
    return Controller(load_layout(layout), **options)


class Controller:
    """Scripted task choice and shortest-path movement, shared by every condition.

    The controller is fixed across conditions, so any difference in outcome
    comes from whether a message was sent.
    """

    # Fixed expansion order for reachability checks that only need to know
    # whether a route exists, not which shortest route is taken.
    ROUTE_DIRECTIONS = tuple(Direction.ALL_DIRECTIONS)

    # With ``route_around``, a receiver takes a detour around the sender's
    # announced path only if it is at most this many steps longer.
    ROUTE_AROUND_SLACK = 2

    def __init__(
        self,
        mdp,
        *,
        set_down=False,
        fetch_limit=False,
        ingredients=ONION_ONLY,
        random_starts=False,
        observe=False,
        private_choice=False,
        observe_level=None,
        view_range=None,
        route_around=False,
    ):
        """Build the controller for one layout.

        All options default to off, which is the controller every committed
        result uses. Without them, an agent holding an item it cannot use has
        no task and stands still (see diagnostics.py).

        ``set_down``: an agent holding an onion or dish it cannot use puts it
        on the nearest empty counter, and agents pick such items up again
        when they can use them.
        ``fetch_limit``: an agent fetches an onion or dish only while the
        items already held or on counters fall short of what the pots need.
        This reads the teammate's held item, so it overlaps with what a
        message tells the receiver.
        ``ingredients``: what the controller fetches and cooks. With
        ``TWO_RECIPES`` an agent fetches onions or tomatoes, adds only to a
        pot that is empty or holds its ingredient alone, names that
        ingredient in its intent, and starts any pot whose ingredients are
        mixed so the pot is not blocked for the rest of the episode.
        ``random_starts``: each seed draws both players' start tiles from
        the empty floor instead of using the layout's fixed tiles (see
        start_state).
        ``observe``: a receiver that gets no message watches its teammate
        instead. It predicts the teammate's intent from the visible state
        with the public rule (see predict_intent) and gives way to that
        prediction exactly as it would to a message. A message, when sent,
        replaces the prediction. Without this option a receiver plans as if
        its teammate were absent.
        ``observe_level``: how much of the teammate a watching receiver can
        see. None keeps the original watcher, which sees everything, and its
        metrics. An explicit level also counts conflict ticks
        (ObservationMetrics). One of OBSERVE_LEVELS:
        "full" sees the teammate's position, facing and held item, as None
        does; "hidden_item" sees whether the teammate holds something but
        not what; "view" sees the teammate fully only within ``view_range``
        tiles of Manhattan distance and predicts nothing beyond; "blind"
        never predicts, which behaves exactly like a receiver without
        ``observe``. See predict_intent.
        ``private_choice``: an agent holding an ingredient draws which pot
        to add it to at random instead of taking the nearest, and in
        two-recipe kitchens an empty-handed agent draws which ingredient to
        fetch. A choice is kept until it is done or no longer available
        (see private_candidates). The draws are private, so watching the
        agent cannot predict them, but a message announces them.
        ``route_around``: a receiver that keeps its task after a message
        routes around the tiles on the sender's announced path, when such a
        detour is at most ROUTE_AROUND_SLACK steps longer. Task choice is
        unchanged, so this only changes how messages affect movement. It
        tests whether messages can prevent physical obstruction, not just
        duplicate commitments (see route_around.py).
        """
        self.mdp = mdp
        self.set_down = set_down
        self.fetch_limit = fetch_limit
        self.route_around = route_around
        self.ingredients = tuple(ingredients)
        self.two_recipe = len(self.ingredients) > 1
        self.random_starts = random_starts
        if observe_level not in (None, *OBSERVE_LEVELS):
            raise ValueError(f"Unknown observe_level {observe_level!r}")
        if (observe_level == "view") != (view_range is not None):
            raise ValueError("view_range is required with, and only with, observe_level 'view'")
        self.observe = observe
        self.observe_level = observe_level
        self.view_range = view_range
        self.private_choice = private_choice
        self.begin_episode(None)
        self.floor = frozenset(mdp.get_valid_player_positions())

        # Per-instance cache: every argument is hashable, and routes depend only
        # on the static layout plus these arguments.
        self.route = lru_cache(maxsize=8192)(self._route)
        self.path_tiles = lru_cache(maxsize=8192)(self._path_tiles)

    def _path_tiles(self, position, target):
        """Floor tiles on one shortest walk from ``position`` to beside ``target``.

        Breadth-first search over floor tiles in a fixed direction order,
        ignoring facing and the other agent. Returns a frozenset that excludes
        ``position``, or an empty set when ``target`` cannot be reached.
        """
        goals = {
            Action.move_in_direction(target, direction) for direction in self.ROUTE_DIRECTIONS
        }
        previous = {position: None}
        queue = deque([position])
        while queue:
            tile = queue.popleft()
            if tile in goals:
                path = []
                while previous[tile] is not None:
                    path.append(tile)
                    tile = previous[tile]
                return frozenset(path)
            for direction in self.ROUTE_DIRECTIONS:
                step = Action.move_in_direction(tile, direction)
                if step in self.floor and step not in previous:
                    previous[step] = tile
                    queue.append(step)
        return frozenset()

    def _route(self, position, facing, target, occupied, directions, avoid=frozenset()):
        """Return the number of steps and the first action needed to interact.

        Breadth-first search over (tile, facing) pairs, because an agent must
        face the target tile to interact with it. The step count includes the
        final INTERACT. ``occupied`` is a tile to route around, such as the
        teammate's position, and ``avoid`` is a set of further tiles to route
        around. ``directions`` fixes the expansion order, which
        breaks ties between equally short routes. Returns None if the target
        cannot be reached.
        """
        # Queue entries: (tile, facing, first action taken, steps so far).
        queue = deque([(position, facing, None, 0)])
        visited = {(position, facing)}
        while queue:
            tile, orientation, first_action, distance = queue.popleft()
            if Action.move_in_direction(tile, orientation) == target:
                return distance + 1, (
                    Action.INTERACT if first_action is None else first_action
                )
            for direction in directions:
                destination = Action.move_in_direction(tile, direction)
                if destination == occupied or destination in avoid:
                    continue
                # Stepping toward a counter changes facing without moving.
                next_tile = destination if destination in self.floor else tile
                next_state = (next_tile, direction)
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append(
                        (
                            next_tile,
                            direction,
                            direction if first_action is None else first_action,
                            distance + 1,
                        )
                    )
        return None

    def candidates(self, state, player):
        """List tasks based on what the player is carrying and which pots are open."""
        # get_pot_states returns a defaultdict, so missing keys are empty lists.
        pots = self.mdp.get_pot_states(state)
        if not player.has_object():
            if (pots["ready"] or pots["cooking"]) and not (
                self.fetch_limit and self.handoff_supply_met(state, "dish")
            ):
                yield from (
                    Intent("fetch_dish", tile)
                    for tile in self.mdp.get_dish_dispenser_locations()
                )
            # A pot with three ingredients waits for an INTERACT
            # ("start_soup") before it cooks. In two-recipe kitchens a mixed
            # pot can take no more ingredients, so it is started at once.
            yield from (
                Intent("start_soup", tile)
                for tile in pots["3_items"] + self.mixed_pots(state, pots)
            )
            for ingredient in self.ingredients:
                if self.use_targets(state, ingredient) and not (
                    self.fetch_limit and self.handoff_supply_met(state, ingredient)
                ):
                    yield from (
                        Intent(f"fetch_{ingredient}", tile)
                        for tile in self.dispensers(ingredient)
                    )
            if self.set_down:
                # Reuse items set down on a counter, but only items this
                # agent can take to a pot itself. Otherwise an agent in a
                # split kitchen would pick up what it just handed over.
                for tile, item in sorted(self.counter_objects(state).items()):
                    if item in CARRIED_ITEMS and self.can_use(
                        state, player, item, self.ROUTE_DIRECTIONS
                    ):
                        yield Intent(f"pickup_{item}", tile)
        elif player.get_object().name in INGREDIENTS:
            ingredient = player.get_object().name
            recipe = ingredient if self.two_recipe else None
            for tile in self.use_targets(state, ingredient):
                task = (
                    "finish_filling" if tile in pots["2_items"] else f"add_{ingredient}"
                )
                yield Intent(task, tile, recipe)
        elif player.get_object().name == "dish":
            yield from (
                Intent("plate_soup", tile) for tile in pots["ready"] + pots["cooking"]
            )
        else:
            yield from (
                Intent("deliver_soup", tile)
                for tile in self.mdp.get_serving_locations()
            )

    def decide(
        self, state, index, directions, message=None, back_off=(), teammate=None
    ):
        """Choose an intended task and the action to take this tick.

        Picks the nearest reachable candidate task. ``message`` is the
        teammate's announced intent, if one was sent this tick. ``back_off``
        lists directions to try stepping aside after a collision.
        ``teammate`` is the teammate's player index, ``1 - index`` by default.
        """
        teammate_index = 1 - index if teammate is None else teammate
        player = state.players[index]
        teammate = state.players[teammate_index]
        if self.private_choice:
            self.drop_finished_choice(player, index)
        # After a collision, one player tries to step aside before choosing a task.
        for direction in back_off:
            tile = Action.move_in_direction(player.position, direction)
            if tile in self.floor and tile != teammate.position:
                return None, direction

        candidates = list(self.candidates(state, player))
        if self.private_choice:
            candidates = self.private_candidates(
                state, index, directions, message, candidates
            )
        options = self._options(
            state, index, directions, message, candidates, teammate_index
        )
        if not options and not self._options(
            state, index, directions, None, candidates, teammate_index
        ):
            # Only reached when no direct task is reachable even without a
            # message, as in a split kitchen. A receiver that gives way still
            # waits, as before. Layouts where every target is reachable never
            # get here.
            options = self._options(
                state, index, directions, message,
                self.handoffs(state, index, directions, teammate_index),
                teammate_index,
            )
            if not options and self.set_down and player.has_object():
                # An agent holding an item it cannot use sets it down on the
                # nearest empty counter instead of standing still.
                item = player.get_object().name
                if item in CARRIED_ITEMS:
                    on_counters = self.counter_objects(state)
                    options = self._options(
                        state, index, directions, message,
                        (
                            Intent(f"set_down_{item}", tile)
                            for tile in self.mdp.get_counter_locations()
                            if tile not in on_counters
                        ),
                        teammate_index,
                    )
        if options:
            # Equal distances keep the order from candidates().
            _, intent, action = min(options, key=lambda option: option[0])
            return intent, action
        return None, Action.STAY

    def begin_episode(self, seed):
        """Reset per-episode private state before an episode with ``seed``."""
        self.seed = seed
        # Each agent's committed private choice, as (kind, key), and how
        # many choices it has drawn so far this episode.
        self.choices = [None, None]
        self.draws = [0, 0]

    def private_state(self):
        """Copy of the private choice state, for side calls to decide."""
        return list(self.choices), list(self.draws)

    def restore_private_state(self, saved):
        self.choices, self.draws = list(saved[0]), list(saved[1])

    def private_draw(self, index, keys):
        """Draw agent ``index``'s next private choice from sorted ``keys``.

        The k-th draw of an agent in an episode always uses the same random
        stream, keyed by (seed, agent, k), whatever the send policy does.
        """
        rng = Random(f"private:{self.seed}:{index}:{self.draws[index]}")
        self.draws[index] += 1
        return keys[int(rng.random() * len(keys))]

    def drop_finished_choice(self, player, index):
        """Forget a choice once its task is done.

        An ingredient choice is done when the agent holds something, and a
        pot choice when it no longer holds an ingredient.
        """
        choice = self.choices[index]
        holding_ingredient = (
            player.has_object() and player.get_object().name in INGREDIENTS
        )
        if choice is not None and (
            (choice[0] == "ingredient" and player.has_object())
            or (choice[0] == "pot" and not holding_ingredient)
        ):
            self.choices[index] = None

    def private_candidates(self, state, index, directions, message, candidates):
        """Keep only the ingredient fetches or pot additions an agent chose.

        Empty-handed agents with more than one ingredient to fetch choose an
        ingredient. Agents holding an ingredient choose a pot. Other tasks,
        such as fetching a dish, still compete by distance. The choice is
        drawn among the options the agent can take this tick, after giving
        way to a message, and drawn again when the kept choice is no longer
        among them.
        """
        player = state.players[index]
        if not player.has_object():
            if len(self.ingredients) < 2:
                return candidates
            kind = "ingredient"
            group = [
                intent for intent in candidates
                if intent.task.removeprefix("fetch_") in INGREDIENTS
            ]

            def key(intent):
                return intent.task.removeprefix("fetch_")
        elif player.get_object().name in INGREDIENTS:
            kind = "pot"
            group = [
                intent for intent in candidates
                if intent.task.startswith("add_") or intent.task == "finish_filling"
            ]

            def key(intent):
                return intent.target
        else:
            return candidates
        available = sorted(
            {key(intent) for _, intent, _ in self._options(
                state, index, directions, message, group
            )}
        )
        if not available:
            return candidates
        choice = self.choices[index]
        if choice is None or choice[0] != kind or choice[1] not in available:
            choice = (kind, self.private_draw(index, available))
            self.choices[index] = choice
        return [
            intent for intent in candidates
            if intent not in group or key(intent) == choice[1]
        ]

    def predict_intent(self, state, index):
        """Predict player ``index``'s intent from what its teammate can see.

        The public rule: the player's nearest candidate task by route, using
        what it holds, its position and facing, the pots and the counters,
        with ties kept in candidates() order. It ignores the player's private
        state, such as committed choices, so it can be wrong. None when the
        player has no reachable candidate.

        observe_level limits what the watcher, the other player, sees:
        "blind" predicts nothing; "view" predicts nothing when the player is
        more than view_range tiles away (Manhattan distance); "hidden_item"
        uses the public rule while the player is empty-handed, which is
        visible, and otherwise assumes it carries an unknown ingredient to
        the nearest pot with room (see hidden_item_intent).
        """
        player = state.players[index]
        level = self.observe_level
        if level == "blind":
            return None
        if level == "view":
            watcher = state.players[1 - index].position
            distance = sum(abs(a - b) for a, b in zip(player.position, watcher))
            if distance > self.view_range:
                return None
        if level == "hidden_item" and player.has_object():
            return self.hidden_item_intent(state, player)
        return self.nearest_intent(player, self.candidates(state, player))

    def hidden_item_intent(self, state, player):
        """Prediction for a player seen holding something unknown.

        It is assumed to carry an ingredient the watcher cannot name to the
        nearest pot with room, so it conflicts with any ingredient the
        watcher would add there (recipe UNKNOWN_RECIPE). In onion-only
        kitchens recipes are not tracked, so additions never conflict.
        """
        pots = self.mdp.get_pot_states(state)
        recipe = UNKNOWN_RECIPE if self.two_recipe else None
        return self.nearest_intent(
            player,
            (
                Intent("add_unknown", tile, recipe)
                for tile in pots["empty"] + pots["1_items"] + pots["2_items"]
            ),
        )

    def nearest_intent(self, player, intents):
        """The intent with the shortest route, ties kept in order, or None."""
        best = None
        for intent in intents:
            route = self.route(
                player.position, player.orientation, intent.target, None,
                self.ROUTE_DIRECTIONS,
            )
            if route is not None and (best is None or route[0] < best[0]):
                best = (route[0], intent)
        return None if best is None else best[1]

    def new_metrics(self):
        """Empty per-episode metrics with the fields this controller reports."""
        if self.observe and self.observe_level is not None:
            return ObservationMetrics()
        if self.observe or self.private_choice:
            return KitchenMetrics()
        return RecipeMetrics() if self.two_recipe else Metrics()

    def counter_objects(self, state):
        """Map each counter tile holding an object to that object's name."""
        pots = set(self.mdp.get_pot_locations())
        return {
            tile: obj.name for tile, obj in state.objects.items() if tile not in pots
        }

    def dispensers(self, ingredient):
        """Dispenser tiles for an ingredient."""
        if ingredient == "onion":
            return self.mdp.get_onion_dispenser_locations()
        return self.mdp.get_tomato_dispenser_locations()

    def use_targets(self, state, item):
        """Pot tiles where an ingredient or a dish can be used right now.

        An ingredient goes in a pot that is empty or holds only that
        ingredient and has room. The controller never fetches an ingredient
        it does not cook, so in onion-only kitchens this is every pot with
        room, in the order empty, one item, two items.
        """
        pots = self.mdp.get_pot_states(state)
        if item in INGREDIENTS:
            if item not in self.ingredients:
                return []
            return [
                tile
                for tile in pots["empty"] + pots["1_items"] + pots["2_items"]
                if all(
                    name == item
                    for name in (
                        state.get_object(tile).ingredients
                        if state.has_object(tile)
                        else ()
                    )
                )
            ]
        return pots["ready"] + pots["cooking"]

    def mixed_pots(self, state, pots):
        """Pots with fewer than three ingredients of more than one kind.

        Only two-recipe kitchens can mix a pot. Full mixed pots are already
        in pots["3_items"].
        """
        if not self.two_recipe:
            return []
        return [
            tile
            for tile in pots["1_items"] + pots["2_items"]
            if len(set(state.get_object(tile).ingredients)) > 1
        ]

    def can_use(self, state, player, item, directions):
        """True when ``player`` can reach a pot that takes ``item``."""
        return any(
            self.route(player.position, player.orientation, tile, None, directions)
            is not None
            for tile in self.use_targets(state, item)
        )

    def handoff_supply_met(self, state, item):
        """True when counters and hands already hold every ``item`` the pots need."""
        if item in INGREDIENTS:
            # Free slots in pots that take this ingredient. In onion-only
            # kitchens: three per empty pot, two per one-item pot, one per
            # two-item pot.
            demand = sum(
                3
                - (
                    len(state.get_object(tile).ingredients)
                    if state.has_object(tile)
                    else 0
                )
                for tile in self.use_targets(state, item)
            )
        else:
            pots = self.mdp.get_pot_states(state)
            demand = len(pots["ready"]) + len(pots["cooking"])
        supply = sum(name == item for name in self.counter_objects(state).values())
        supply += sum(
            p.has_object() and p.get_object().name == item for p in state.players
        )
        return supply >= demand

    def handoffs(self, state, index, directions, teammate=None):
        """Counter drops and pickups for an agent that cannot reach a pot itself."""
        player = state.players[index]
        teammate = state.players[1 - index if teammate is None else teammate]
        on_counters = self.counter_objects(state)
        if player.has_object():
            item = player.get_object().name
            if item not in CARRIED_ITEMS or not self.can_use(
                state, teammate, item, directions
            ):
                return
            for tile in self.mdp.get_counter_locations():
                # The teammate must be able to collect from this counter.
                if tile not in on_counters and self.route(
                    teammate.position, teammate.orientation, tile, None, directions
                ):
                    yield Intent(f"drop_{item}", tile)
        else:
            for tile, item in sorted(on_counters.items()):
                if item in CARRIED_ITEMS and self.can_use(
                    state, player, item, directions
                ):
                    yield Intent(f"pickup_{item}", tile)

    def _options(self, state, index, directions, message, intents, teammate=None):
        """Score each reachable intent as (steps, intent, first action)."""
        player = state.players[index]
        teammate = state.players[1 - index if teammate is None else teammate]
        options = []
        for intent in intents:
            if intent.task in ("fetch_onion", "fetch_tomato", "fetch_dish"):
                item = intent.task.removeprefix("fetch_")
                # Fetching for a teammate across a counter: stop once enough
                # items are already waiting. Never triggers when this agent
                # can use the item itself.
                if not self.can_use(state, player, item, directions) and (
                    not self.can_use(state, teammate, item, directions)
                    or self.handoff_supply_met(state, item)
                ):
                    continue
            # Plan as if the teammate were absent. Collisions are resolved by
            # the simulator and the back-off step above.
            route = self.route(
                player.position, player.orientation, intent.target, None, directions
            )
            if route is None:
                continue
            distance, action = route
            if intent.conflicts_with(message):
                # Give way if the sender can get there as quickly while avoiding
                # us. With route_around off, this is the only place a message
                # changes behavior.
                sender_route = self.route(
                    teammate.position,
                    teammate.orientation,
                    intent.target,
                    player.position,
                    directions,
                )
                if sender_route is not None and sender_route[0] <= distance:
                    continue
            if self.route_around and message is not None and message.target is not None:
                # Keep the task, but step off the sender's announced path when
                # a short detour exists. The task is still ranked by its
                # undetoured distance, so the choice of task does not change.
                avoid = self.path_tiles(teammate.position, message.target) - {
                    player.position
                }
                detour = self.route(
                    player.position, player.orientation, intent.target, None,
                    directions, avoid,
                )
                if detour is not None and detour[0] <= distance + self.ROUTE_AROUND_SLACK:
                    action = detour[1]
            # Walk to a cooking pot with a dish, then wait until the soup is ready.
            if (
                intent.task == "plate_soup"
                and action == Action.INTERACT
                and not state.get_object(intent.target).is_ready
            ):
                action = Action.STAY
            options.append((distance, intent, action))
        return options

    def ruined_starts(self, state, next_state):
        """Ingredient counts of soups that began cooking with no matching order.

        A pot that was empty or idle in ``state`` and is cooking in
        ``next_state`` started this tick. Its soup is ruined when no order
        accepts its recipe, as with a mix of onions and tomatoes.
        """
        ruined = []
        for tile in self.mdp.get_pot_locations():
            soup = next_state.objects.get(tile)
            before = state.objects.get(tile)
            if (
                soup is not None
                and not soup.is_idle
                and (before is None or before.is_idle)
                and soup.recipe not in next_state.all_orders
            ):
                ruined.append(len(soup.ingredients))
        return ruined

    def start_state(self, seed):
        """The episode's start state for ``seed``.

        By default the layout's fixed start tiles. With ``random_starts``,
        two distinct floor tiles drawn from their own seeded stream, so the
        draw depends only on the seed and leaves run_episode's random
        numbers unchanged. Paired conditions of a seed start identically.
        """
        state = self.mdp.get_standard_start_state()
        if self.random_starts:
            tiles = Random(f"start-tiles:{seed}").sample(sorted(self.floor), 2)
            for player, tile in zip(state.players, tiles):
                player.update_pos_and_or(tile, player.orientation)
        return state

    def attempted_position(self, player, action):
        """Return the destination before the simulator resolves player collisions.

        Used to count moves that a collision cancels.
        """
        if action == Action.INTERACT:
            return player.position
        tile = Action.move_in_direction(player.position, action)
        return tile if tile in self.floor else player.position


# The gate sees the shared kitchen state and the sender's own intent. The
# receiver has yet to choose either its private intent or its action.
SendPolicy = Callable[[Controller, OvercookedState, int, Intent | None], bool]


def silent(controller, state, sender, intent):
    """Never send. The no-communication baseline."""
    return False


def always_send(controller, state, sender, intent):
    """Send every tick. The full sequential-communication baseline."""
    return True


def competition_distances(
    controller: Controller,
    state: OvercookedState,
    sender: int,
    intent: Intent | None,
    teammate: int | None = None,
) -> tuple[int, int] | None:
    """Find a reachable exclusive target the teammate could also use.

    Returns (sender steps, teammate steps) when a message could change the
    receiver's choice, or None otherwise. A message only redirects the
    receiver when the receiver would pick a conflicting intent (see
    Intent.conflicts_with) and the sender can get there at least as fast
    while routing around the receiver. In two-recipe kitchens that includes
    a teammate who could carry a different ingredient to the same empty pot.
    This mirrors the give-way test in Controller.decide. ``teammate`` is the
    receiver's player index, ``1 - sender`` by default.
    """
    # A non-exclusive task can still conflict when it adds an ingredient to a
    # pot the teammate could fill with a different one.
    if intent is None or (intent.task not in EXCLUSIVE_TASKS and intent.recipe is None):
        return None

    player = state.players[sender]
    teammate = state.players[1 - sender if teammate is None else teammate]
    # Candidate eligibility depends on visible held objects and the kitchen.
    # The teammate's task choice and route tie-breaking are private.
    if not any(
        intent.conflicts_with(task) for task in controller.candidates(state, teammate)
    ):
        return None

    # A fixed direction order suffices because only shortest distances matter.
    directions = tuple(Direction.ALL_DIRECTIONS)
    sender_route = controller.route(
        player.position, player.orientation, intent.target, teammate.position, directions
    )
    teammate_route = controller.route(
        teammate.position, teammate.orientation, intent.target, None, directions
    )
    if (
        sender_route is None
        or teammate_route is None
        or sender_route[0] > teammate_route[0]
    ):
        return None
    return sender_route[0], teammate_route[0]


def conflict_rule(controller, state, sender, intent):
    """Heuristic gate: send only when the message could redirect the receiver."""
    return competition_distances(controller, state, sender, intent) is not None


def run_episode(
    controller,
    seed,
    send_policy: SendPolicy,
    *,
    capture_trace: bool = False,
    observe_reward: Callable[[int], None] | None = None,
    observe_tick: Callable[["Tick"], None] | None = None,
):
    """Run an episode with optional reward observation and first-message tracing.

    Each tick, the sender picks its intent, the gate decides whether to send
    it, and then the receiver picks its intent with or without the message.
    Both actions are applied together. ``observe_reward`` receives the team
    reward from every tick, in order. ``observe_tick`` receives a ``Tick``
    describing every tick, for the viewer. Neither changes the episode.

    Every random draw comes from ``seed`` and is made the same way whatever
    the send policy does. Two conditions run with the same seed therefore
    differ only through the messages.
    """
    rng = Random(seed)
    directions = tuple(
        tuple(rng.sample(list(Direction.ALL_DIRECTIONS), 4)) for _ in range(2)
    )
    state = controller.start_state(seed)
    controller.begin_episode(seed)
    for player, order in zip(state.players, directions):
        player.update_pos_and_or(player.position, order[0])

    metrics = controller.new_metrics()
    trace = None
    collision = False
    for tick in range(HORIZON):
        # Alternate who chooses first. Both actions still happen together.
        sender = (seed + tick) % 2
        receiver = 1 - sender
        # After a collision, one randomly chosen player steps aside next tick.
        # Draw on every tick so paired scenarios share recovery randomness.
        recovery_player = rng.randrange(2)
        back_off_directions = rng.sample(list(Direction.ALL_DIRECTIONS), 4)
        back_off_player = recovery_player if collision else None
        receiver_back_off = back_off_directions if receiver == back_off_player else ()
        sender_intent, sender_action = controller.decide(
            state,
            sender,
            directions[sender],
            back_off=back_off_directions if sender == back_off_player else (),
        )
        send = send_policy(controller, state, sender, sender_intent)
        message = (sender_intent or Intent("idle", None)) if send else None
        # A watching receiver uses its prediction of the sender's intent when
        # no message arrives. A message always replaces the prediction.
        prediction = None
        if controller.observe and message is None:
            prediction = controller.predict_intent(state, sender)
            metrics.predictions += 1
            metrics.wrong_predictions += prediction != sender_intent
            if controller.observe_level is not None:
                # Side call: what the receiver would choose with no
                # information. It must not change private choices.
                saved = controller.private_state()
                uninformed, _ = controller.decide(
                    state, receiver, directions[receiver], back_off=receiver_back_off
                )
                controller.restore_private_state(saved)
                metrics.record_conflict(sender_intent, prediction, uninformed)
        receiver_intent, receiver_action = controller.decide(
            state,
            receiver,
            directions[receiver],
            message=message if message is not None else prediction,
            back_off=receiver_back_off,
        )
        metrics.messages_sent += message is not None
        metrics.duplicate_commitments += (
            sender_intent is not None and sender_intent.conflicts_with(receiver_intent)
        )

        if capture_trace and message is not None and trace is None:
            # A side call: it must not change the receiver's private choices.
            saved = controller.private_state()
            silent_intent, silent_action = controller.decide(
                state,
                receiver,
                directions[receiver],
                back_off=receiver_back_off,
            )
            controller.restore_private_state(saved)
            if silent_action != receiver_action:
                trace = {
                    "seed": seed,
                    "tick": tick,
                    "back_off_player": back_off_player,
                    "back_off_directions": back_off_directions if collision else (),
                    "receiver_directions": directions[receiver],
                    "sender": sender,
                    "receiver": receiver,
                    "state": state.to_dict(),
                    "message": message.to_dict(),
                    "silent_receiver_intent": silent_intent.to_dict()
                    if silent_intent is not None
                    else None,
                    "silent_receiver_action": silent_action,
                    "messaged_receiver_intent": receiver_intent.to_dict()
                    if receiver_intent is not None
                    else None,
                    "messaged_receiver_action": receiver_action,
                }

        actions = [None, None]
        actions[sender], actions[receiver] = sender_action, receiver_action
        old_positions = tuple(player.position for player in state.players)
        attempted = tuple(
            controller.attempted_position(player, action)
            for player, action in zip(state.players, actions)
        )
        next_state, info = controller.mdp.get_state_transition(state, tuple(actions))
        collision = controller.mdp.is_transition_collision(old_positions, attempted)
        if collision:
            # Count floor moves canceled by the collision.
            metrics.blocked_moves += sum(
                old != proposed and new.position == old
                for old, proposed, new in zip(
                    old_positions, attempted, next_state.players
                )
            )
        reward = sum(info["sparse_reward_by_agent"])
        metrics.team_return += reward
        if observe_reward is not None:
            observe_reward(reward)
        if observe_tick is not None:
            intents = [None, None]
            intents[sender], intents[receiver] = sender_intent, receiver_intent
            observe_tick(
                Tick(
                    state=state,
                    sender=sender,
                    intents=tuple(intents),
                    message=message,
                    blocked=tuple(
                        proposed
                        if collision and old != proposed and new.position == old
                        else None
                        for old, proposed, new in zip(
                            old_positions, attempted, next_state.players
                        )
                    ),
                    duplicate=sender_intent is not None
                    and sender_intent.conflicts_with(receiver_intent),
                    reward=reward,
                )
            )
        # Count only deliveries that pay. The simulator also logs a delivery
        # for a soup no order accepts, which pays 0 (only possible in
        # two-recipe kitchens).
        metrics.completed_orders += sum(
            delivered and paid > 0
            for delivered, paid in zip(
                info["event_infos"]["soup_delivery"], info["sparse_reward_by_agent"]
            )
        )
        if controller.two_recipe:
            for ingredients in controller.ruined_starts(state, next_state):
                metrics.ruined_soups += 1
                metrics.wasted_ingredients += ingredients
        state = next_state
    return metrics, trace


def run_pilot():
    results = {"horizon": HORIZON, "scenario_count": SCENARIOS, "layouts": {}}
    for layout in LAYOUTS:
        controller = Controller(OvercookedGridworld.from_layout_name(layout))
        episodes = []
        trace = None
        for seed in range(SCENARIOS):
            # Each seed pairs the two conditions on the same starting setup.
            silent_metrics, _ = run_episode(controller, seed, silent)
            send_metrics, episode_trace = run_episode(
                controller, seed, always_send, capture_trace=trace is None
            )
            episodes.append(
                {
                    "seed": seed,
                    "silent": asdict(silent_metrics),
                    "always_send": asdict(send_metrics),
                }
            )
            if trace is None:
                trace = episode_trace
        averages = {
            condition: {
                metric: mean(episode[condition][metric] for episode in episodes)
                for metric in asdict(Metrics())
            }
            for condition in ("silent", "always_send")
        }
        results["layouts"][layout] = {
            "means": averages,
            "trace": trace,
            "episodes": episodes,
        }
        controller.route.cache_clear()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write JSON to this file. Defaults to stdout."
    )
    args = parser.parse_args()
    output = json.dumps(run_pilot(), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

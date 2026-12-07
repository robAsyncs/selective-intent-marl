"""Tests for the two-recipe kitchen: layout, recipe conflicts, heuristic and metrics.

The simulator keeps recipe values and cook times in a class-level Recipe
configuration that every new OvercookedGridworld overwrites, so each test
builds its kitchen right before running episodes in it.
"""

import unittest

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState

from pilot import (
    Controller,
    Intent,
    competition_distances,
    load_layout,
    make_controller,
)

EAST, WEST = (1, 0), (-1, 0)
UPPER_POT, LOWER_POT = (3, 2), (3, 3)


def kitchen_state(controller, held=(None, None), pots=None):
    """Start state with players either side of the upper pot, facing it.

    ``held`` gives each player's item name or None. ``pots`` maps a pot tile
    to (onions, tomatoes).
    """
    state = controller.mdp.get_standard_start_state()
    for player, position, facing, item in zip(
        state.players, ((2, 2), (4, 2)), (EAST, WEST), held
    ):
        player.update_pos_and_or(position, facing)
        if item is not None:
            player.set_object(ObjectState(item, position))
    for tile, (onions, tomatoes) in (pots or {}).items():
        state.add_object(SoupState.get_soup(tile, num_onions=onions, num_tomatoes=tomatoes))
    return state


class TwoRecipeLayoutTests(unittest.TestCase):
    def test_layout_loads_from_grid(self):
        mdp = load_layout("two_recipe")
        self.assertEqual(mdp.get_pot_locations(), [UPPER_POT, LOWER_POT])
        self.assertEqual(mdp.get_onion_dispenser_locations(), [(0, 1)])
        self.assertEqual(mdp.get_tomato_dispenser_locations(), [(6, 1)])
        orders = mdp.get_standard_start_state().all_orders
        self.assertEqual(
            sorted(order.ingredients for order in orders),
            [("onion",) * 3, ("tomato",) * 3],
        )

    def test_bundled_layouts_still_load_by_name(self):
        self.assertEqual(load_layout("cramped_room").layout_name, "cramped_room")


class RecipeConflictTests(unittest.TestCase):
    def test_different_ingredients_for_the_same_pot_conflict(self):
        onion = Intent("add_onion", UPPER_POT, "onion")
        self.assertTrue(onion.conflicts_with(Intent("add_tomato", UPPER_POT, "tomato")))
        self.assertTrue(onion.conflicts_with(Intent("finish_filling", UPPER_POT, "tomato")))
        self.assertFalse(onion.conflicts_with(Intent("add_onion", UPPER_POT, "onion")))
        self.assertFalse(onion.conflicts_with(Intent("add_tomato", LOWER_POT, "tomato")))
        # Onion-only kitchens carry no recipe, so add_onion never conflicts.
        self.assertFalse(
            Intent("add_onion", UPPER_POT).conflicts_with(Intent("add_onion", UPPER_POT))
        )

    def test_trace_form_omits_a_missing_recipe(self):
        self.assertEqual(Intent("fetch_dish", (0, 3)).to_dict(), {"task": "fetch_dish", "target": (0, 3)})
        self.assertEqual(
            Intent("add_tomato", UPPER_POT, "tomato").to_dict()["recipe"], "tomato"
        )

    def test_ingredient_goes_only_to_an_empty_or_matching_pot(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "tomato"), {UPPER_POT: (1, 0)})
        onion = list(controller.candidates(state, state.players[0]))
        tomato = list(controller.candidates(state, state.players[1]))
        self.assertEqual(
            onion,
            [Intent("add_onion", LOWER_POT, "onion"), Intent("add_onion", UPPER_POT, "onion")],
        )
        self.assertEqual(tomato, [Intent("add_tomato", LOWER_POT, "tomato")])

    def test_mixed_pot_is_started_to_clear_it(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, pots={UPPER_POT: (1, 1)})
        tasks = list(controller.candidates(state, state.players[0]))
        self.assertIn(Intent("start_soup", UPPER_POT), tasks)
        # Nobody fetches an ingredient for the mixed pot.
        self.assertNotIn(UPPER_POT, controller.use_targets(state, "onion"))
        self.assertNotIn(UPPER_POT, controller.use_targets(state, "tomato"))

    def test_onion_only_controller_ignores_tomato_dispensers(self):
        controller = Controller(load_layout("cramped_corridor"))
        state = controller.mdp.get_standard_start_state()
        tasks = {intent.task for intent in controller.candidates(state, state.players[0])}
        self.assertIn("fetch_onion", tasks)
        self.assertNotIn("fetch_tomato", tasks)


class RecipeHeuristicTests(unittest.TestCase):
    def test_sends_when_teammate_could_add_a_different_ingredient(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "tomato"))
        intent = Intent("add_onion", UPPER_POT, "onion")
        self.assertEqual(competition_distances(controller, state, 0, intent), (1, 1))

    def test_silent_when_teammate_carries_the_same_ingredient(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "onion"))
        intent = Intent("add_onion", UPPER_POT, "onion")
        self.assertIsNone(competition_distances(controller, state, 0, intent))

    def test_silent_when_the_pot_already_holds_the_senders_ingredient(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "tomato"), {UPPER_POT: (1, 0)})
        intent = Intent("add_onion", UPPER_POT, "onion")
        self.assertIsNone(competition_distances(controller, state, 0, intent))


if __name__ == "__main__":
    unittest.main()

"""Tests for the two-recipe kitchen: layout, recipe conflicts, heuristic and metrics.

The simulator keeps recipe values and cook times in a class-level Recipe
configuration that every new OvercookedGridworld overwrites, so each test
builds its kitchen right before running episodes in it.
"""

import unittest

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState

from pilot import (
    load_layout,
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


if __name__ == "__main__":
    unittest.main()

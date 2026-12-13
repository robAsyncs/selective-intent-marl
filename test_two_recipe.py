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
    Metrics,
    always_send,
    competition_distances,
    load_layout,
    make_controller,
    run_episode,
    silent,
)

SOUTH, NORTH = (0, 1), (0, -1)
LEFT_POT, RIGHT_POT = (2, 2), (4, 2)


def kitchen_state(controller, held=(None, None), pots=None):
    """Start state with players above and below the left pot, facing it.

    ``held`` gives each player's item name or None. ``pots`` maps a pot tile
    to (onions, tomatoes).
    """
    state = controller.mdp.get_standard_start_state()
    for player, position, facing, item in zip(
        state.players, ((2, 1), (2, 3)), (SOUTH, NORTH), held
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
        self.assertEqual(mdp.get_pot_locations(), [LEFT_POT, RIGHT_POT])
        # Both ingredients are the same distance from each pot.
        self.assertEqual(mdp.get_onion_dispenser_locations(), [(3, 0)])
        self.assertEqual(mdp.get_tomato_dispenser_locations(), [(3, 4)])
        orders = mdp.get_standard_start_state().all_orders
        self.assertEqual(
            sorted(order.ingredients for order in orders),
            [("onion",) * 3, ("tomato",) * 3],
        )

    def test_one_recipe_control_keeps_the_geometry(self):
        two, one = load_layout("two_recipe"), load_layout("one_recipe")
        self.assertEqual(one.get_pot_locations(), two.get_pot_locations())
        self.assertEqual(one.get_onion_dispenser_locations(), [(3, 0), (3, 4)])
        self.assertEqual(one.get_tomato_dispenser_locations(), [])
        self.assertEqual(
            [order.ingredients for order in one.get_standard_start_state().all_orders],
            [("onion",) * 3],
        )
        control = make_controller("one_recipe")
        self.assertFalse(control.two_recipe)
        self.assertTrue(control.random_starts and control.set_down and control.fetch_limit)
        self.assertEqual(control.floor, make_controller("two_recipe").floor)

    def test_bundled_layouts_still_load_by_name(self):
        self.assertEqual(load_layout("cramped_room").layout_name, "cramped_room")


class RecipeConflictTests(unittest.TestCase):
    def test_different_ingredients_for_the_same_pot_conflict(self):
        onion = Intent("add_onion", LEFT_POT, "onion")
        self.assertTrue(onion.conflicts_with(Intent("add_tomato", LEFT_POT, "tomato")))
        self.assertTrue(onion.conflicts_with(Intent("finish_filling", LEFT_POT, "tomato")))
        self.assertFalse(onion.conflicts_with(Intent("add_onion", LEFT_POT, "onion")))
        self.assertFalse(onion.conflicts_with(Intent("add_tomato", RIGHT_POT, "tomato")))
        # Onion-only kitchens carry no recipe, so add_onion never conflicts.
        self.assertFalse(
            Intent("add_onion", LEFT_POT).conflicts_with(Intent("add_onion", LEFT_POT))
        )

    def test_trace_form_omits_a_missing_recipe(self):
        self.assertEqual(Intent("fetch_dish", (0, 3)).to_dict(), {"task": "fetch_dish", "target": (0, 3)})
        self.assertEqual(
            Intent("add_tomato", LEFT_POT, "tomato").to_dict()["recipe"], "tomato"
        )

    def test_ingredient_goes_only_to_an_empty_or_matching_pot(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "tomato"), {LEFT_POT: (1, 0)})
        onion = list(controller.candidates(state, state.players[0]))
        tomato = list(controller.candidates(state, state.players[1]))
        self.assertEqual(
            onion,
            [Intent("add_onion", RIGHT_POT, "onion"), Intent("add_onion", LEFT_POT, "onion")],
        )
        self.assertEqual(tomato, [Intent("add_tomato", RIGHT_POT, "tomato")])

    def test_mixed_pot_is_started_to_clear_it(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, pots={LEFT_POT: (1, 1)})
        tasks = list(controller.candidates(state, state.players[0]))
        self.assertIn(Intent("start_soup", LEFT_POT), tasks)
        # Nobody fetches an ingredient for the mixed pot.
        self.assertNotIn(LEFT_POT, controller.use_targets(state, "onion"))
        self.assertNotIn(LEFT_POT, controller.use_targets(state, "tomato"))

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
        intent = Intent("add_onion", LEFT_POT, "onion")
        self.assertEqual(competition_distances(controller, state, 0, intent), (1, 1))

    def test_silent_when_teammate_carries_the_same_ingredient(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "onion"))
        intent = Intent("add_onion", LEFT_POT, "onion")
        self.assertIsNone(competition_distances(controller, state, 0, intent))

    def test_silent_when_the_pot_already_holds_the_senders_ingredient(self):
        controller = make_controller("two_recipe")
        state = kitchen_state(controller, ("onion", "tomato"), {LEFT_POT: (1, 0)})
        intent = Intent("add_onion", LEFT_POT, "onion")
        self.assertIsNone(competition_distances(controller, state, 0, intent))


class RecipeMetricTests(unittest.TestCase):
    def test_counts_a_mixed_soup_when_it_starts_cooking(self):
        controller = make_controller("two_recipe")
        before = kitchen_state(controller, pots={LEFT_POT: (1, 1), RIGHT_POT: (3, 0)})
        after = before.deepcopy()
        for tile in (LEFT_POT, RIGHT_POT):
            after.get_object(tile).begin_cooking()
        # Only the mixed soup is ruined. A soup already cooking is not new.
        self.assertEqual(controller.ruined_starts(before, after), [2])
        self.assertEqual(controller.ruined_starts(after, after), [])

    def test_episode_counts_ruined_soups_and_only_paid_orders(self):
        # The original script, on a seed where silence mixes two pots.
        controller = make_controller("two_recipe", set_down=False, fetch_limit=False)
        quiet, _ = run_episode(controller, 101, silent)
        loud, _ = run_episode(controller, 101, always_send)
        self.assertEqual((quiet.ruined_soups, quiet.wasted_ingredients), (2, 4))
        self.assertEqual((loud.ruined_soups, loud.wasted_ingredients), (0, 0))
        # Ruined soups are delivered for 0 and are not completed orders.
        for metrics in (quiet, loud):
            self.assertEqual(metrics.team_return, 20 * metrics.completed_orders)

    def test_onion_only_kitchens_keep_the_original_metrics(self):
        controller = make_controller("cramped_room")
        metrics, _ = run_episode(controller, 0, silent)
        self.assertIs(type(metrics), Metrics)


class RandomStartTests(unittest.TestCase):
    def test_start_tiles_depend_only_on_the_seed(self):
        mdp = load_layout("two_recipe")
        fixed = Controller(mdp)
        drawn = Controller(mdp, random_starts=True)
        self.assertEqual(
            [p.position for p in fixed.start_state(5).players],
            list(mdp.start_player_positions),
        )
        tiles = [tuple(p.position for p in drawn.start_state(seed).players) for seed in range(40)]
        self.assertEqual(tiles[:5], [
            tuple(p.position for p in drawn.start_state(seed).players) for seed in range(5)
        ])
        for first, second in tiles:
            self.assertNotEqual(first, second)
            self.assertIn(first, drawn.floor)
            self.assertIn(second, drawn.floor)
        self.assertGreater(len(set(tiles)), 10)

    def test_two_recipe_kitchen_draws_start_tiles(self):
        self.assertTrue(make_controller("two_recipe").random_starts)
        self.assertFalse(make_controller("two_recipe", random_starts=False).random_starts)
        self.assertFalse(make_controller("cramped_room").random_starts)

    def test_two_recipe_kitchen_uses_the_primary_script(self):
        primary = make_controller("two_recipe")
        self.assertTrue(primary.set_down and primary.fetch_limit)
        original = make_controller("two_recipe", set_down=False, fetch_limit=False)
        self.assertFalse(original.set_down or original.fetch_limit)
        bundled = make_controller("cramped_room")
        self.assertFalse(bundled.set_down or bundled.fetch_limit)

    def test_paired_runs_start_identically(self):
        controller = make_controller("two_recipe")
        starts = []
        for policy in (silent, always_send):
            seen = []
            run_episode(controller, 7, policy, observe_tick=seen.append)
            starts.append([(p.position, p.orientation) for p in seen[0].state.players])
        self.assertEqual(starts[0], starts[1])


class GoDecisionTests(unittest.TestCase):
    def test_go_needs_a_soup_of_gain_and_half_of_it_after_the_opening(self):
        from experiments import go_decision

        def gain(iqm, low, high):
            return {"iqm_difference": iqm, "iqm_difference_95_percent_interval": [low, high]}

        late = gain(12, 4, 20)
        self.assertTrue(go_decision(gain(20, 19.28, 20), late))
        # (a) fails: under one soup, or an interval touching zero.
        self.assertFalse(go_decision(gain(19.9, 5, 30), late))
        self.assertFalse(go_decision(gain(25, 0, 40), late))
        # (b) fails: under half the gain, or an interval touching zero.
        self.assertFalse(go_decision(gain(26.48, 22.64, 30.08), gain(4.24, 0.32, 7.92)))
        self.assertFalse(go_decision(gain(20, 15, 25), gain(10, 0, 20)))
        self.assertTrue(go_decision(gain(20, 15, 25), gain(10, 1, 20)))

    def test_opening_gates_split_the_episode_at_the_same_tick(self):
        from types import SimpleNamespace

        from experiments import opening_gate

        before, after = SimpleNamespace(timestep=9), SimpleNamespace(timestep=10)
        self.assertTrue(opening_gate(10)(None, before, 0, None))
        self.assertFalse(opening_gate(10)(None, after, 0, None))
        self.assertFalse(opening_gate(10, opening=False)(None, before, 0, None))
        self.assertTrue(opening_gate(10, opening=False)(None, after, 0, None))


class KitchenSweepTests(unittest.TestCase):
    def test_probe_collection_does_not_depend_on_rollout_order(self):
        from unittest.mock import patch

        from learned import collect_send_probes, rollout

        controller = make_controller("two_recipe")

        def backwards(jobs):
            # Run the jobs in reverse, as a pool might finish them, then
            # hand them back in job order.
            done = [rollout(controller, *job) for job in reversed(jobs)]
            return done[::-1]

        with patch("learned.TRAINING_SEEDS", range(1000, 1003)):
            serial = collect_send_probes(controller)
            mapped = collect_send_probes(None, backwards)
        self.assertGreater(sum(map(len, serial.values())), 0)
        self.assertEqual(repr(list(serial.items())), repr(list(mapped.items())))

    def test_recipe_counts_only_where_the_kitchen_reports_them(self):
        from experiments import SWEEP_COMPARISONS, recipe_counts

        names = {name for pair in SWEEP_COMPARISONS for name in pair}

        def conditions(extra):
            return {
                name: {"episodes": [{"seed": seed, **extra} for seed in range(4)]}
                for name in names
            }

        counted = recipe_counts(conditions({"ruined_soups": 1, "wasted_ingredients": 2}))
        self.assertEqual(set(counted), {"ruined_soups", "wasted_ingredients"})
        self.assertEqual(
            counted["ruined_soups"]["comparisons"]["learned_vs_silent"]["iqm_difference"], 0
        )
        self.assertEqual(recipe_counts(conditions({})), {})


if __name__ == "__main__":
    unittest.main()

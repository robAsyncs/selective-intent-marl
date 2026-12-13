import unittest

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState

from pilot import Controller, Intent, always_send, competition_distances, silent
from versus import (
    PLAYERS,
    choose_sniper,
    contested_pots,
    go_decision,
    load_layout,
    resolve_collisions,
    run_versus_episode,
    snipe_decision,
)

POT = (2, 3)


class VersusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controller = Controller(load_layout())

    def state(self, placements, pot=None):
        """placements: player index -> (position, facing, held item or None)."""
        state = self.controller.mdp.get_standard_start_state()
        for index, (position, facing, item) in placements.items():
            player = state.players[index]
            player.update_pos_and_or(position, facing)
            if item is not None:
                player.set_object(ObjectState(item, position))
        if pot is not None:
            state.add_object(pot)
        return state

    def snipe_state(self, opponent_item=None, far_opponent=(6, 5)):
        # Player 0 stands at the pot from above, player 2 from below.
        return self.state(
            {
                0: ((2, 2), Direction.SOUTH, None),
                1: ((6, 1), Direction.NORTH, None),
                2: ((2, 4), Direction.NORTH, opponent_item),
                3: (far_opponent, Direction.NORTH, None),
            },
            SoupState.get_soup(POT, num_onions=3),
        )

    def test_layout_gives_each_team_its_own_half_and_shared_pots(self):
        mdp = self.controller.mdp
        self.assertEqual(mdp.num_players, 4)
        state = mdp.get_standard_start_state()
        for index in PLAYERS:
            player = state.players[index]
            reachable = {
                tile
                for tile in mdp.get_dish_dispenser_locations()
                + mdp.get_serving_locations()
                + mdp.get_onion_dispenser_locations()
                if self.controller.route(
                    player.position, player.orientation, tile, None, Controller.ROUTE_DIRECTIONS
                )
            }
            # One onion dispenser, one dish dispenser, one window per half.
            self.assertEqual(len(reachable), 3)
            for pot in mdp.get_pot_locations():
                self.assertIsNotNone(
                    self.controller.route(
                        player.position, player.orientation, pot, None, Controller.ROUTE_DIRECTIONS
                    )
                )

    def test_nearby_opponent_snipes_start_and_plate_messages(self):
        state = self.snipe_state()
        for task in ("start_soup", "plate_soup"):
            self.assertEqual(choose_sniper(self.controller, state, 0, Intent(task, POT), {}), 2)
        dish = self.snipe_state(opponent_item="dish")
        self.assertEqual(choose_sniper(self.controller, dish, 0, Intent("plate_soup", POT), {}), 2)

    def test_no_snipe_for_other_tasks_busy_hands_or_a_pot_already_sniped(self):
        state = self.snipe_state()
        self.assertIsNone(choose_sniper(self.controller, state, 0, Intent("fetch_dish", (4, 0)), {}))
        self.assertIsNone(choose_sniper(self.controller, state, 0, None, {}))
        self.assertIsNone(
            choose_sniper(self.controller, state, 0, Intent("plate_soup", POT), {3: POT})
        )
        onion = self.snipe_state(opponent_item="onion")
        self.assertIsNone(choose_sniper(self.controller, onion, 0, Intent("plate_soup", POT), {}))

    def test_slack_limits_how_far_an_opponent_may_be(self):
        # Player 2 holds an onion, so only the far player 3 could react. It
        # needs 6 steps against the announcer's 1.
        state = self.snipe_state(opponent_item="onion")
        message = Intent("start_soup", POT)
        self.assertIsNone(choose_sniper(self.controller, state, 0, message, {}, slack=4))
        self.assertEqual(choose_sniper(self.controller, state, 0, message, {}, slack=5), 3)

    def test_sniper_fetches_a_dish_then_waits_at_the_uncooked_pot(self):
        empty = self.snipe_state()
        intent, _ = snipe_decision(
            self.controller, empty, 2, Controller.ROUTE_DIRECTIONS, POT
        )
        self.assertEqual(intent, Intent("fetch_dish", (4, 6)))
        dish = self.snipe_state(opponent_item="dish")
        self.assertEqual(
            snipe_decision(self.controller, dish, 2, Controller.ROUTE_DIRECTIONS, POT),
            (Intent("plate_soup", POT), Action.STAY),
        )

    def test_only_colliding_players_are_held(self):
        old = ((1, 1), (2, 1), (1, 5), (2, 5))
        # Team A swaps tiles; team B moves freely.
        final, pairs = resolve_collisions(old, ((2, 1), (1, 1), (1, 4), (3, 5)))
        self.assertEqual(final, ((1, 1), (2, 1), (1, 4), (3, 5)))
        self.assertEqual(pairs, [(0, 1)])
        # Player 2 walks into player 1, who stays. Player 3 heads for the
        # tile player 2 meant to leave, so it is held as well. Player 0 moves.
        old = ((5, 5), (2, 3), (2, 4), (3, 4))
        final, pairs = resolve_collisions(old, ((6, 5), (2, 3), (2, 3), (2, 4)))
        self.assertEqual(final, ((6, 5), (2, 3), (2, 4), (3, 4)))
        self.assertEqual(pairs, [(1, 2), (2, 3)])

    def test_contested_pots_need_both_teams(self):
        state = self.snipe_state()
        both = [Action.INTERACT, Action.STAY, Action.INTERACT, Action.STAY]
        self.assertEqual(contested_pots(self.controller, state, both), {POT})
        one_team = [Action.INTERACT, Action.STAY, Action.STAY, Action.STAY]
        self.assertEqual(contested_pots(self.controller, state, one_team), set())

    def test_teammate_argument_defaults_to_the_other_player(self):
        state = self.snipe_state()
        intent = Intent("start_soup", POT)
        self.assertEqual(
            competition_distances(self.controller, state, 0, intent),
            competition_distances(self.controller, state, 0, intent, teammate=1),
        )
        directions = Controller.ROUTE_DIRECTIONS
        self.assertEqual(
            self.controller.decide(state, 0, directions),
            self.controller.decide(state, 0, directions, teammate=1),
        )

    def test_leaks_are_nested_across_rates_and_need_a_message(self):
        def leaked_ticks(rate):
            ticks = []
            run_versus_episode(
                self.controller, 2000, always_send, rate, horizon=60,
                observe_tick=lambda record: record["leaked"] and ticks.append(record["tick"]),
            )
            return set(ticks)

        quarter, full = leaked_ticks(0.25), leaked_ticks(1.0)
        self.assertTrue(quarter)
        self.assertLess(quarter, full)
        self.assertEqual(len(full), 60)
        self.assertEqual(leaked_ticks(0.0), set())
        # Silent sends nothing, so the leak rate cannot change its episode.
        self.assertEqual(
            run_versus_episode(self.controller, 2000, silent, 0.0, horizon=60),
            run_versus_episode(self.controller, 2000, silent, 1.0, horizon=60),
        )


    def test_go_needs_half_the_benefit_and_an_interval_clear_of_zero(self):
        def leak(iqm, low, high):
            return {"iqm_difference": iqm, "iqm_difference_95_percent_interval": [low, high]}

        benefit = {"iqm_difference": 14.72}
        self.assertTrue(go_decision(leak(-13.92, -18.0, -9.6), benefit))
        self.assertTrue(go_decision(leak(-7.36, -10.0, -4.0), benefit))
        self.assertFalse(go_decision(leak(-7.0, -10.0, -4.0), benefit))
        self.assertFalse(go_decision(leak(-13.92, -18.0, 0.5), benefit))

if __name__ == "__main__":
    unittest.main()

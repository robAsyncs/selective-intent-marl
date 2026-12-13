"""Tests for the watching receiver (observe option)."""

import unittest
from dataclasses import asdict

from pilot import (
    HORIZON,
    KitchenMetrics,
    Intent,
    Metrics,
    always_send,
    make_controller,
    run_episode,
    silent,
)
from test_two_recipe import LEFT_POT, RIGHT_POT, kitchen_state

DIRECTIONS = ((0, -1), (0, 1), (1, 0), (-1, 0))


class WatchingTests(unittest.TestCase):
    def test_off_by_default(self):
        for layout in ("cramped_room", "one_recipe", "two_recipe"):
            self.assertFalse(make_controller(layout).observe)
        self.assertIs(type(run_episode(make_controller("cramped_room"), 0, silent)[0]), Metrics)

    def test_predicts_the_teammates_nearest_task_from_what_it_holds(self):
        controller = make_controller("two_recipe", observe=True)
        state = kitchen_state(controller, held=("onion", "tomato"))
        self.assertEqual(
            controller.predict_intent(state, 0), Intent("add_onion", LEFT_POT, "onion")
        )
        # Nothing held: the nearest fetch, with ties kept in candidate order.
        state = kitchen_state(controller)
        self.assertEqual(controller.predict_intent(state, 1).task, "fetch_tomato")

    def test_receiver_gives_way_to_the_prediction_as_to_a_message(self):
        controller = make_controller("two_recipe", observe=True)
        state = kitchen_state(controller, held=("onion", "tomato"))
        blind, _ = controller.decide(state, 1, DIRECTIONS)
        self.assertEqual(blind, Intent("add_tomato", LEFT_POT, "tomato"))
        prediction = controller.predict_intent(state, 0)
        watching, _ = controller.decide(state, 1, DIRECTIONS, message=prediction)
        self.assertEqual(watching, Intent("add_tomato", RIGHT_POT, "tomato"))

    def test_a_message_replaces_the_prediction(self):
        for layout in ("one_recipe", "two_recipe"):
            blind, _ = run_episode(make_controller(layout), 101, always_send)
            watching, _ = run_episode(make_controller(layout, observe=True), 101, always_send)
            self.assertIsInstance(watching, KitchenMetrics)
            self.assertEqual(watching.predictions, 0)
            # Every receiver had a message, so watching changes nothing.
            shared = asdict(blind)
            self.assertEqual({key: asdict(watching)[key] for key in shared}, shared)

    def test_silent_watcher_predicts_every_tick(self):
        metrics, _ = run_episode(make_controller("two_recipe", observe=True), 101, silent)
        self.assertEqual(metrics.predictions, HORIZON)
        self.assertLessEqual(metrics.wrong_predictions, metrics.predictions)



class DifferenceInDifferencesTests(unittest.TestCase):
    def setUp(self):
        from random import Random

        rng = Random(5)
        self.seeds = range(40)
        self.base = {seed: rng.randrange(200, 300) for seed in self.seeds}
        self.trial = {seed: value + rng.randrange(-5, 40) for seed, value in self.base.items()}

    def test_matches_the_paired_comparison_when_the_control_has_no_effect(self):
        from experiments import compare_paired, difference_in_differences

        control = {seed: 250 for seed in self.seeds}
        did = difference_in_differences(self.trial, self.base, control, control)
        paired = compare_paired(self.trial, self.base)
        self.assertEqual(did["iqm_difference_in_differences"], paired["iqm_difference"])
        # Kitchen A resamples with the same stream as compare_paired.
        self.assertEqual(
            did["iqm_difference_in_differences_95_percent_interval"],
            paired["iqm_difference_95_percent_interval"],
        )
        self.assertAlmostEqual(did["mean_difference_in_differences"], paired["mean_difference"])

    def test_identical_kitchens_give_zero_with_an_interval_around_it(self):
        from experiments import difference_in_differences

        did = difference_in_differences(self.trial, self.base, self.trial, self.base)
        self.assertEqual(did["iqm_difference_in_differences"], 0)
        low, high = did["iqm_difference_in_differences_95_percent_interval"]
        # Independent resamples of each kitchen, so the interval is not degenerate.
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_go_needs_a_soup_of_gain_and_a_positive_difference(self):
        from experiments import hidden_intent_go

        def gain(value, low, high):
            return {"iqm_difference": value, "iqm_difference_95_percent_interval": [low, high]}

        def did(value, low, high):
            return {
                "iqm_difference_in_differences": value,
                "iqm_difference_in_differences_95_percent_interval": [low, high],
            }

        self.assertTrue(hidden_intent_go(gain(24, 10, 30), did(8, 1, 15)))
        self.assertFalse(hidden_intent_go(gain(18, 10, 30), did(8, 1, 15)))
        self.assertFalse(hidden_intent_go(gain(24, -1, 30), did(8, 1, 15)))
        self.assertFalse(hidden_intent_go(gain(24, 10, 30), did(8, -1, 15)))
        self.assertFalse(hidden_intent_go(gain(24, 10, 30), did(-2, -6, -1)))


if __name__ == "__main__":
    unittest.main()

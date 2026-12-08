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


if __name__ == "__main__":
    unittest.main()

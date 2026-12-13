"""Tests for private task choices (private_choice option)."""

import unittest
from dataclasses import asdict

from pilot import Intent, KitchenMetrics, always_send, make_controller, run_episode, silent
from test_two_recipe import LEFT_POT, RIGHT_POT, kitchen_state
from test_watching import DIRECTIONS


def recorded_draws(controller):
    """Wrap private_draw to record (agent, k, keys, choice) for every draw."""
    draws = []
    draw = controller.private_draw

    def record(index, keys):
        k = controller.draws[index]
        choice = draw(index, keys)
        draws.append((index, k, tuple(keys), choice))
        return choice

    controller.private_draw = record
    return draws


class PrivateChoiceTests(unittest.TestCase):
    def test_off_by_default(self):
        for layout in ("cramped_room", "one_recipe", "two_recipe"):
            self.assertFalse(make_controller(layout).private_choice)

    def test_reports_kitchen_metrics(self):
        for layout in ("one_recipe", "two_recipe"):
            metrics, _ = run_episode(make_controller(layout, private_choice=True), 101, silent)
            self.assertIsInstance(metrics, KitchenMetrics)
            self.assertEqual(metrics.predictions, 0)

    def test_draws_depend_only_on_seed_agent_and_count(self):
        first, second = make_controller("two_recipe"), make_controller("two_recipe")
        first.begin_episode(7)
        second.begin_episode(7)
        keys = [LEFT_POT, RIGHT_POT]
        sequence = [first.private_draw(0, keys) for _ in range(20)]
        self.assertEqual(sequence, [second.private_draw(0, keys) for _ in range(20)])
        self.assertEqual(set(sequence), set(keys))
        # The other agent and other seeds use their own streams.
        second.begin_episode(7)
        self.assertNotEqual(sequence, [second.private_draw(1, keys) for _ in range(20)])
        second.begin_episode(8)
        self.assertNotEqual(sequence, [second.private_draw(0, keys) for _ in range(20)])

    def test_draws_do_not_depend_on_the_gate(self):
        for layout in ("one_recipe", "two_recipe"):
            by_gate = []
            for gate in (silent, always_send):
                controller = make_controller(layout, private_choice=True, observe=True)
                draws = recorded_draws(controller)
                run_episode(controller, 101, gate)
                by_gate.append({(i, k, keys): choice for i, k, keys, choice in draws})
            shared = by_gate[0].keys() & by_gate[1].keys()
            self.assertTrue(shared)
            for draw in shared:
                self.assertEqual(by_gate[0][draw], by_gate[1][draw])

    def test_pot_choice_is_random_and_kept(self):
        targets = set()
        for seed in range(20):
            controller = make_controller("two_recipe", private_choice=True)
            controller.begin_episode(seed)
            state = kitchen_state(controller, held=(None, "onion"))
            intent, _ = controller.decide(state, 1, DIRECTIONS)
            targets.add(intent.target)
            for _ in range(3):
                self.assertEqual(controller.decide(state, 1, DIRECTIONS)[0], intent)
            self.assertEqual(controller.draws[1], 1)
        # Player 1 is next to the left pot, yet sometimes chooses the right one.
        self.assertEqual(targets, {LEFT_POT, RIGHT_POT})

    def test_ingredient_choice_is_random_in_two_recipe_only(self):
        tasks = set()
        for seed in range(20):
            controller = make_controller("two_recipe", private_choice=True)
            controller.begin_episode(seed)
            tasks.add(controller.decide(kitchen_state(controller), 1, DIRECTIONS)[0].task)
        self.assertEqual(tasks, {"fetch_onion", "fetch_tomato"})
        control = make_controller("one_recipe", private_choice=True)
        control.begin_episode(0)
        control.decide(kitchen_state(control), 1, DIRECTIONS)
        self.assertEqual(control.draws, [0, 0])

    def test_choice_ends_when_done(self):
        controller = make_controller("two_recipe", private_choice=True)
        controller.begin_episode(0)
        controller.decide(kitchen_state(controller, held=(None, "onion")), 1, DIRECTIONS)
        self.assertEqual(controller.choices[1][0], "pot")
        controller.decide(kitchen_state(controller, held=(None, "dish")), 1, DIRECTIONS)
        self.assertIsNone(controller.choices[1])

    def test_choice_is_drawn_again_when_the_receiver_gives_way(self):
        for seed in range(20):
            controller = make_controller("two_recipe", private_choice=True)
            controller.begin_episode(seed)
            state = kitchen_state(controller, held=("tomato", "onion"))
            controller.decide(state, 1, DIRECTIONS)
            if controller.choices[1] == ("pot", LEFT_POT):
                break
        message = Intent("add_tomato", LEFT_POT, "tomato")
        intent, _ = controller.decide(state, 1, DIRECTIONS, message=message)
        self.assertEqual(intent.target, RIGHT_POT)
        self.assertEqual(controller.choices[1], ("pot", RIGHT_POT))

    def test_watcher_predicts_with_the_public_rule(self):
        controller = make_controller("two_recipe", private_choice=True, observe=True)
        for seed in range(20):
            controller.begin_episode(seed)
            state = kitchen_state(controller, held=(None, "onion"))
            controller.decide(state, 1, DIRECTIONS)
            self.assertEqual(
                controller.predict_intent(state, 1), Intent("add_onion", LEFT_POT, "onion")
            )

    def test_trace_capture_does_not_change_the_episode(self):
        controller = make_controller("two_recipe", private_choice=True, observe=True)
        plain, _ = run_episode(controller, 101, always_send)
        traced, trace = run_episode(controller, 101, always_send, capture_trace=True)
        self.assertEqual(asdict(plain), asdict(traced))


if __name__ == "__main__":
    unittest.main()

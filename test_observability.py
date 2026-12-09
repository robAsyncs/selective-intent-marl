"""Tests for the watcher's observation levels (observe_level option)."""

import unittest
from dataclasses import asdict

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState

from pilot import (
    HORIZON,
    Intent,
    KitchenMetrics,
    ObservationMetrics,
    always_send,
    make_controller,
    run_episode,
    silent,
)
from test_two_recipe import LEFT_POT, RIGHT_POT, kitchen_state
from test_watching import DIRECTIONS


def watcher(layout="two_recipe", level="full", view_range=None):
    return make_controller(layout, observe=True, observe_level=level, view_range=view_range)


def holding(controller, item, teammate_at=None):
    """Kitchen state where player 0 holds ``item``; player 1 holds nothing."""
    state = kitchen_state(controller, held=(item, None))
    if teammate_at is not None:
        state.players[0].update_pos_and_or(teammate_at, (0, 1))
        if item is not None:
            state.players[0].remove_object()
            state.players[0].set_object(ObjectState(item, teammate_at))
    return state


class ObservationLevelTests(unittest.TestCase):
    def test_default_keeps_the_original_watcher(self):
        controller = make_controller("two_recipe", observe=True)
        self.assertIsNone(controller.observe_level)
        metrics, _ = run_episode(controller, 101, silent)
        self.assertIs(type(metrics), KitchenMetrics)
        explicit, _ = run_episode(watcher(level="full"), 101, silent)
        self.assertIsInstance(explicit, ObservationMetrics)
        shared = asdict(metrics)
        self.assertEqual({key: asdict(explicit)[key] for key in shared}, shared)

    def test_rejects_unknown_levels_and_stray_ranges(self):
        with self.assertRaises(ValueError):
            watcher(level="partial")
        with self.assertRaises(ValueError):
            watcher(level="view")
        with self.assertRaises(ValueError):
            watcher(level="full", view_range=2)

    def test_hidden_item_does_not_read_what_is_held(self):
        controller = watcher(level="hidden_item")
        predictions = {
            item: controller.predict_intent(holding(controller, item), 0)
            for item in ("onion", "tomato", "dish")
        }
        self.assertEqual(len(set(predictions.values())), 1)
        prediction = predictions["onion"]
        self.assertEqual(prediction.target, LEFT_POT)
        # Treated as a possible conflict with any ingredient at that pot.
        for recipe in ("onion", "tomato"):
            self.assertTrue(Intent(f"add_{recipe}", LEFT_POT, recipe).conflicts_with(prediction))
        self.assertFalse(Intent("add_onion", RIGHT_POT, "onion").conflicts_with(prediction))
        # Empty hands are visible, so the public rule applies as at full.
        empty = holding(controller, None)
        self.assertEqual(
            controller.predict_intent(empty, 0), watcher().predict_intent(empty, 0)
        )

    def test_hidden_item_never_conflicts_on_additions_with_one_recipe(self):
        controller = watcher("one_recipe", level="hidden_item")
        prediction = controller.predict_intent(holding(controller, "onion"), 0)
        self.assertFalse(Intent("add_onion", prediction.target).conflicts_with(prediction))

    def test_view_sees_only_within_range(self):
        full = watcher()
        near = holding(full, "onion")  # Manhattan distance 2 from (2,3).
        far = holding(full, "onion", teammate_at=(5, 1))  # Distance 5.
        for view_range, sees_near, sees_far in ((1, False, False), (2, True, False), (5, True, True)):
            controller = watcher(level="view", view_range=view_range)
            for state, sees in ((near, sees_near), (far, sees_far)):
                expected = full.predict_intent(state, 0) if sees else None
                self.assertEqual(controller.predict_intent(state, 0), expected)

    def test_view_out_of_range_ignores_what_is_held(self):
        controller = watcher(level="view", view_range=1)
        for item in ("onion", "tomato", "dish", None):
            state = holding(controller, item, teammate_at=(5, 1))
            self.assertIsNone(controller.predict_intent(state, 0))

    def test_blind_behaves_like_no_watching(self):
        for layout in ("one_recipe", "two_recipe"):
            blind, _ = run_episode(watcher(layout, "blind"), 101, silent)
            plain, _ = run_episode(make_controller(layout), 101, silent)
            self.assertEqual(blind.team_return, plain.team_return)
            self.assertEqual(blind.messages_sent, plain.messages_sent)
            self.assertEqual(blind.blocked_moves, plain.blocked_moves)
            self.assertEqual(blind.predictions, HORIZON)
            self.assertEqual(blind.missed_conflicts, blind.conflict_ticks)

    def test_a_message_replaces_every_level(self):
        for layout in ("one_recipe", "two_recipe"):
            plain, _ = run_episode(make_controller(layout), 101, always_send)
            shared = asdict(plain)
            for level, view_range in (("full", None), ("hidden_item", None), ("view", 1), ("blind", None)):
                metrics, _ = run_episode(watcher(layout, level, view_range), 101, always_send)
                self.assertEqual({key: asdict(metrics)[key] for key in shared}, shared)
                self.assertEqual((metrics.predictions, metrics.conflict_ticks), (0, 0))


class ConflictTickTests(unittest.TestCase):
    def setUp(self):
        self.sender = Intent("add_onion", LEFT_POT, "onion")
        self.uninformed = Intent("add_tomato", LEFT_POT, "tomato")

    def test_a_conflict_is_missed_without_a_conflicting_prediction(self):
        metrics = ObservationMetrics()
        metrics.record_conflict(self.sender, None, self.uninformed)
        metrics.record_conflict(self.sender, Intent("add_onion", RIGHT_POT, "onion"), self.uninformed)
        self.assertEqual((metrics.conflict_ticks, metrics.missed_conflicts), (2, 2))
        self.assertEqual(metrics.conflict_wrong_predictions, 2)

    def test_a_conflicting_prediction_catches_the_conflict(self):
        metrics = ObservationMetrics()
        metrics.record_conflict(self.sender, self.sender, self.uninformed)
        unknown = Intent("add_unknown", LEFT_POT, "unknown")
        metrics.record_conflict(self.sender, unknown, self.uninformed)
        self.assertEqual((metrics.conflict_ticks, metrics.missed_conflicts), (2, 0))
        # The unknown-ingredient guess catches the conflict but is not exact.
        self.assertEqual(metrics.conflict_wrong_predictions, 1)

    def test_ticks_without_a_conflict_are_not_counted(self):
        metrics = ObservationMetrics()
        metrics.record_conflict(self.sender, None, Intent("add_onion", LEFT_POT, "onion"))
        metrics.record_conflict(self.sender, None, None)
        self.assertEqual(metrics.conflict_ticks, 0)



class ObservabilityStatisticTests(unittest.TestCase):
    def setUp(self):
        from random import Random

        rng = Random(3)
        self.seeds = range(40)
        self.always = {seed: rng.randrange(250, 320) for seed in self.seeds}
        self.full = {seed: self.always[seed] - rng.randrange(-5, 5) for seed in self.seeds}
        self.limited = {seed: self.always[seed] - rng.randrange(10, 40) for seed in self.seeds}

    def test_gain_change_with_a_shared_trial_is_the_baseline_difference(self):
        from experiments import compare_paired, paired_gain_change

        change = paired_gain_change(self.always, self.limited, self.always, self.full)
        direct = compare_paired(self.full, self.limited)
        self.assertAlmostEqual(change["iqm_change"], direct["iqm_difference"])
        for ours, theirs in zip(
            change["iqm_change_95_percent_interval"],
            direct["iqm_difference_95_percent_interval"],
        ):
            self.assertAlmostEqual(ours, theirs)
        low, high = change["iqm_change_95_percent_interval"]
        self.assertGreater(low, 0)
        self.assertLessEqual(low, change["iqm_change"])
        self.assertLessEqual(change["iqm_change"], high)

    def test_missed_conflict_rate_pools_ticks(self):
        from experiments import missed_conflict_change, missed_conflict_rate

        def condition(pairs):
            return {
                "episodes": [
                    {"seed": seed, "conflict_ticks": ticks, "missed_conflicts": missed}
                    for seed, (ticks, missed) in enumerate(pairs)
                ]
            }

        full = condition([(10, 0), (30, 3)])
        limited = condition([(10, 5), (30, 27)])
        self.assertEqual(missed_conflict_rate(full), 3 / 40)
        self.assertEqual(missed_conflict_rate(limited, [1, 1]), 27 / 30)
        change = missed_conflict_change(limited, full)
        self.assertAlmostEqual(change["rate_change"], 32 / 40 - 3 / 40)

    def test_go_rule(self):
        from experiments import observability_go

        def gain(value, low, high):
            return {"iqm_difference": value, "iqm_difference_95_percent_interval": [low, high]}

        up = {"hidden_item": {"rate_change": 0.5}, "view_1": {"rate_change": 0.7}}
        good = {"full": gain(-1, -3, 1), "view_1": gain(24, 15, 30)}
        self.assertTrue(observability_go(up, good))
        # A small full gain whose interval excludes zero still passes.
        self.assertTrue(observability_go(up, {**good, "full": gain(3, 1, 5)}))
        self.assertFalse(observability_go(up, {**good, "full": gain(8, 4, 12)}))
        self.assertFalse(observability_go(up, {**good, "view_1": gain(18, 10, 25)}))
        self.assertFalse(observability_go(up, {**good, "view_1": gain(24, -1, 30)}))
        self.assertFalse(observability_go({**up, "hidden_item": {"rate_change": 0}}, good))


if __name__ == "__main__":
    unittest.main()

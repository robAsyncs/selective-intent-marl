"""Tests for gate D's opt-in recipe features."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import learned
from learned import (
    Outcome,
    Probe,
    collect_send_probes,
    fit_send_policy,
    mixed_pot,
    mixing_conflict,
    recipe_features,
    send_features,
    time_bin,
)
from pilot import HORIZON, Intent, make_controller
from test_two_recipe import LEFT_POT, RIGHT_POT, kitchen_state


def watcher(level="view", view_range=1):
    return make_controller("two_recipe", observe=True, observe_level=level, view_range=view_range)


ONION_LEFT = Intent("add_onion", LEFT_POT, "onion")
FINISH_LEFT = Intent("finish_filling", LEFT_POT, "onion")
FETCH_ONION = Intent("fetch_onion", (3, 0))


class RecipeFeatureTests(unittest.TestCase):
    def test_off_by_default_and_eligibility_unchanged(self):
        controller = watcher()
        cases = (
            (("onion", "tomato"), None, ONION_LEFT),
            (("onion", "onion"), None, ONION_LEFT),
            (("onion", "onion"), {LEFT_POT: (2, 0)}, FINISH_LEFT),
            ((None, None), None, FETCH_ONION),
            (("onion", "tomato"), {RIGHT_POT: (1, 1)}, ONION_LEFT),
            (("onion", "tomato"), None, Intent("add_onion", RIGHT_POT, "onion")),
        )
        eligible = 0
        for held, pots, intent in cases:
            state = kitchen_state(controller, held=held, pots=pots)
            short = send_features(controller, state, 0, intent)
            long = send_features(controller, state, 0, intent, recipe=True)
            both = send_features(controller, state, 0, intent, visibility=True, recipe=True)
            visible = send_features(controller, state, 0, intent, visibility=True)
            self.assertEqual(short is None, long is None)
            self.assertEqual(short is None, both is None)
            if short is None:
                continue
            eligible += 1
            self.assertEqual(len(short), 3)
            self.assertEqual(long[:3], short)
            self.assertEqual(len(long), 6)
            # Visibility flags come first, recipe entries last.
            self.assertEqual(both[:6], visible)
            self.assertEqual(both[6:], long[3:])
        self.assertGreaterEqual(eligible, 4)

    def test_mixing_race_between_an_onion_and_a_tomato(self):
        controller = watcher()
        state = kitchen_state(controller, held=("onion", "tomato"))
        features = send_features(controller, state, 0, ONION_LEFT, recipe=True)
        self.assertEqual(features[3:], ("onion", True, False))
        # The tomato carrier's own conflict is a mixing race too.
        tomato = Intent("add_tomato", LEFT_POT, "tomato")
        self.assertTrue(mixing_conflict(controller, state, 1, tomato))

    def test_same_ingredient_is_not_a_mixing_race(self):
        controller = watcher()
        # Two onion carriers at an empty pot do not conflict at all.
        state = kitchen_state(controller, held=("onion", "onion"))
        self.assertIsNone(send_features(controller, state, 0, ONION_LEFT, recipe=True))
        self.assertFalse(mixing_conflict(controller, state, 0, ONION_LEFT))
        # Two onion carriers racing to finish a pot conflict, but not by recipe.
        state = kitchen_state(controller, held=("onion", "onion"), pots={LEFT_POT: (2, 0)})
        features = send_features(controller, state, 0, FINISH_LEFT, recipe=True)
        self.assertEqual(features[0], "finish_filling")
        self.assertEqual(features[3:], ("onion", False, False))

    def test_exclusive_conflict_without_a_recipe(self):
        controller = watcher()
        state = kitchen_state(controller)
        features = send_features(controller, state, 0, FETCH_ONION, recipe=True)
        self.assertIsNotNone(features)
        self.assertEqual(features[3:], (None, False, False))

    def test_mixed_pot_flag(self):
        controller = watcher()
        self.assertFalse(mixed_pot(controller, kitchen_state(controller)))
        pure = kitchen_state(controller, pots={LEFT_POT: (2, 0), RIGHT_POT: (0, 3)})
        self.assertFalse(mixed_pot(controller, pure))
        mixed = kitchen_state(controller, held=("onion", "tomato"), pots={RIGHT_POT: (1, 1)})
        self.assertTrue(mixed_pot(controller, mixed))
        self.assertEqual(
            recipe_features(controller, mixed, 0, ONION_LEFT), ("onion", True, True)
        )

    def test_features_ignore_the_receivers_private_state(self):
        controller = watcher()
        state = kitchen_state(controller, held=("onion", "tomato"))
        before = send_features(controller, state, 0, ONION_LEFT, recipe=True)
        controller.choices = [None, ("pot", RIGHT_POT)]
        controller.draws = [0, 7]
        self.assertEqual(send_features(controller, state, 0, ONION_LEFT, recipe=True), before)


class RecipeProbeTests(unittest.TestCase):
    def test_projected_probes_match_probes_without_recipe(self):
        controller = watcher()
        with patch.object(learned, "TRAINING_SEEDS", range(1000, 1004)):
            direct = collect_send_probes(controller)
            recorded = {}

            def run_rollouts(jobs):
                return [
                    recorded.setdefault(
                        job,
                        learned.rollout(controller, *job, visibility=True, recipe=True),
                    )
                    for job in jobs
                ]

            long = collect_send_probes(None, run_rollouts)
            original = collect_send_probes(None, run_rollouts, project=lambda f: f[:3])
            recipe_only = collect_send_probes(
                None, run_rollouts, project=lambda f: f[:3] + f[6:]
            )
            only = {}

            def run_recipe_rollouts(jobs):
                return [
                    only.setdefault(job, learned.rollout(controller, *job, recipe=True))
                    for job in jobs
                ]

            direct_recipe = collect_send_probes(None, run_recipe_rollouts)
        self.assertEqual(repr(dict(original)), repr(dict(direct)))
        self.assertEqual(repr(dict(recipe_only)), repr(dict(direct_recipe)))
        self.assertTrue(all(len(features) == 9 for _, features in long))
        self.assertTrue(all(len(features) == 6 for _, features in recipe_only))
        self.assertEqual(sum(map(len, long.values())), sum(map(len, direct.values())))

    @patch("learned.recipe_features")
    @patch("learned.competition_distances", return_value=(1, 1))
    def test_fit_separates_states_by_mixed_pot(self, _, extra):
        intent = Intent("add_onion", LEFT_POT, "onion")
        clean = (intent.task, 1, 0, "onion", True, False)
        ruined = (intent.task, 1, 0, "onion", True, True)
        quiet = Outcome(3, None, ())
        paid = Outcome(3, None, ((1, 20),))
        probes = {
            # A message helps only while no pot is ruined.
            (time_bin(3), clean): [Probe(3, quiet, paid)],
            (time_bin(3), ruined): [Probe(3, paid, paid)],
        }
        policy = fit_send_policy(probes, 0.5, recipe=True)
        state = SimpleNamespace(timestep=HORIZON - 3)
        extra.return_value = clean[3:]
        self.assertTrue(policy(None, state, 0, intent))
        extra.return_value = ruined[3:]
        self.assertFalse(policy(None, state, 0, intent))


if __name__ == "__main__":
    unittest.main()

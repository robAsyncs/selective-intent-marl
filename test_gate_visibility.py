"""Tests for gate D's opt-in visibility features."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState

import learned
from learned import (
    Outcome,
    Probe,
    collect_send_probes,
    fit_send_policy,
    prediction_covers,
    receiver_view,
    send_features,
    time_bin,
)
from pilot import HORIZON, Intent, make_controller
from test_two_recipe import LEFT_POT, kitchen_state


def watcher(level="full", view_range=None, layout="two_recipe"):
    return make_controller(layout, observe=True, observe_level=level, view_range=view_range)


def race(controller, sender_at=None):
    """Sender (player 0) holds an onion; the receiver holds a tomato near LEFT_POT."""
    state = kitchen_state(controller, held=("onion", "tomato"))
    if sender_at is not None:
        state.players[0].update_pos_and_or(sender_at, (0, 1))
        state.players[0].remove_object()
        state.players[0].set_object(ObjectState("onion", sender_at))
    return state


ONION_LEFT = Intent("add_onion", LEFT_POT, "onion")
LEVELS = (("full", None), ("hidden_item", None), ("view", 1), ("view", 2), ("blind", None))


class VisibilityFeatureTests(unittest.TestCase):
    def test_off_by_default_and_eligibility_unchanged(self):
        for level, view_range in LEVELS:
            controller = watcher(level, view_range)
            state = race(controller)
            short = send_features(controller, state, 0, ONION_LEFT)
            long = send_features(controller, state, 0, ONION_LEFT, visibility=True)
            self.assertEqual(len(short), 3)
            self.assertEqual(long[:3], short)
            self.assertEqual(len(long), 6)
            far = Intent("add_onion", (4, 2), "onion")
            self.assertEqual(
                send_features(controller, state, 0, far) is None,
                send_features(controller, state, 0, far, visibility=True) is None,
            )

    def test_receiver_view_follows_the_observation_level(self):
        expected = {
            ("full", None): (True, True),
            ("hidden_item", None): (True, False),
            ("view", 1): (False, False),  # Players are 2 tiles apart.
            ("view", 2): (True, True),
            ("blind", None): (False, False),
        }
        for (level, view_range), view in expected.items():
            controller = watcher(level, view_range)
            self.assertEqual(receiver_view(controller, race(controller), 0), view)
        # Empty hands are visible even when items are hidden.
        controller = watcher("hidden_item")
        self.assertEqual(receiver_view(controller, kitchen_state(controller), 0), (True, True))
        # A receiver that does not watch sees nothing.
        plain = make_controller("two_recipe")
        self.assertEqual(receiver_view(plain, race(plain), 0), (False, False))

    def test_prediction_covers_only_when_the_watcher_would_give_way_anyway(self):
        covers = {
            ("full", None): True,
            # The unknown-ingredient prediction conflicts with any addition.
            ("hidden_item", None): True,
            ("view", 1): False,
            ("view", 2): True,
            ("blind", None): False,
        }
        for (level, view_range), expected in covers.items():
            controller = watcher(level, view_range)
            self.assertEqual(prediction_covers(controller, race(controller), 0, ONION_LEFT), expected)
        # The prediction targets another pot when the sender stands nearer it.
        controller = watcher("full")
        state = race(controller, sender_at=(5, 1))
        self.assertFalse(prediction_covers(controller, state, 0, ONION_LEFT))

    def test_features_ignore_the_receivers_private_state(self):
        controller = watcher("view", 2)
        state = race(controller)
        before = send_features(controller, state, 0, ONION_LEFT, visibility=True)
        controller.choices = [None, ("pot", (4, 2))]
        controller.draws = [0, 7]
        self.assertEqual(send_features(controller, state, 0, ONION_LEFT, visibility=True), before)


class VisibilityProbeTests(unittest.TestCase):
    def test_projected_probes_match_probes_without_visibility(self):
        controller = watcher("view", 1)
        with patch.object(learned, "TRAINING_SEEDS", range(1000, 1004)):
            direct = collect_send_probes(controller)
            recorded = {}

            def run_rollouts(jobs):
                return [
                    recorded.setdefault(job, learned.rollout(controller, *job, visibility=True))
                    for job in jobs
                ]

            long = collect_send_probes(None, run_rollouts)
            projected = collect_send_probes(None, run_rollouts, project=lambda f: f[:3])
        self.assertEqual(repr(dict(projected)), repr(dict(direct)))
        self.assertTrue(all(len(features) == 6 for _, features in long))
        self.assertEqual(
            sum(map(len, long.values())), sum(map(len, direct.values()))
        )

    @patch("learned.visibility_features")
    @patch("learned.competition_distances", return_value=(1, 1))
    def test_fit_separates_states_by_visibility(self, _, flags):
        intent = Intent("add_onion", LEFT_POT, "onion")
        seen, unseen = (intent.task, 1, 0, True, True, True), (intent.task, 1, 0, False, False, False)
        quiet = Outcome(3, None, ())
        paid = Outcome(3, None, ((1, 20),))
        probes = {
            # A message helps only when the receiver cannot see the sender.
            (time_bin(3), unseen): [Probe(3, quiet, paid)],
            (time_bin(3), seen): [Probe(3, paid, paid)],
        }
        policy = fit_send_policy(probes, 0.5, visibility=True)
        state = SimpleNamespace(timestep=HORIZON - 3)
        flags.return_value = unseen[3:]
        self.assertTrue(policy(None, state, 0, intent))
        flags.return_value = seen[3:]
        self.assertFalse(policy(None, state, 0, intent))


if __name__ == "__main__":
    unittest.main()

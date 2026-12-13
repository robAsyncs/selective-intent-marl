import unittest
from multiprocessing import Pool
from unittest.mock import patch

from learned import send_features
from versus import _controller, run_versus_episode
from types import SimpleNamespace

from learned import Rollout
from pilot import Intent
from versus_learned import (
    announcement_gate,
    by_seed,
    collect_versus_probes,
    fit_versus_policy,
    probes_from_replays,
    versus_rollout,
)

FEATURES = ("plate_soup", 1, 0)


def announcements(trajectory):
    """Eligible (tick, sent) pairs of each announcement: per agent, a run of
    sender ticks with one intent. Announcements with no eligible tick are
    left out."""
    runs, last = [], {}
    for tick in sorted(trajectory.sends):
        sender, intent, eligible, sent = trajectory.sends[tick]
        if last.get(sender) is None or last[sender][0] != intent:
            last[sender] = (intent, [])
            runs.append(last[sender][1])
        if eligible:
            last[sender][1].append((tick, sent))
    return [run for run in runs if run]


class VersusLearnedTests(unittest.TestCase):
    def test_rollout_records_only_team_a_reward(self):
        controller = _controller()
        trajectory = versus_rollout(controller, 1000, 1.0, 1.0)
        # At rate 1 the rollout sends at every eligible conflict, which is
        # what this gate does too.
        def eligible_send(controller, state, sender, intent):
            return send_features(controller, state, sender, intent) is not None

        metrics = run_versus_episode(controller, 1000, eligible_send, 1.0)
        self.assertEqual(sum(trajectory.rewards), metrics.own_return)
        self.assertNotEqual(metrics.opponent_return, 0)
        self.assertTrue(all(sent for _, sent, _ in trajectory.decisions.values()))

    def test_probes_do_not_depend_on_the_pool(self):
        seeds = range(1000, 1003)
        serial = collect_versus_probes(1.0, seeds)
        with Pool(2) as pool:
            parallel = collect_versus_probes(1.0, seeds, pool=pool)
        self.assertEqual(dict(serial), dict(parallel))
        self.assertTrue(serial)

    @patch("versus_learned.send_features")
    def test_gate_commits_once_per_announcement(self, features):
        calls = []

        def choose(controller, state, sender, intent, features, starts):
            calls.append(starts)
            return len(calls) == 1

        gate = announcement_gate(choose)
        soup, onion, other = Intent("plate_soup", (2, 3)), Intent("fetch_onion", (2, 0)), Intent("plate_soup", (6, 3))
        features.return_value = FEATURES
        self.assertTrue(gate(None, None, 0, soup))  # starts, sends
        self.assertFalse(gate(None, None, 1, onion))  # other agent, own announcement
        features.return_value = None
        self.assertFalse(gate(None, None, 0, soup))  # ineligible repeat stays silent
        features.return_value = FEATURES
        self.assertTrue(gate(None, None, 0, soup))  # repeat keeps the first choice
        self.assertFalse(gate(None, None, 0, other))  # new target, new decision
        self.assertFalse(gate(None, None, 0, other))  # its repeat keeps silent
        self.assertEqual(calls, [True, True, False, False, True, False])

    def test_flipped_announcement_covers_every_repeat_and_ends_with_the_intent(self):
        controller = _controller()
        original = versus_rollout(controller, 1000, 0.0, 1.0, record_sends=True)
        # A silent announcement with several eligible repeats.
        run = next(run for run in announcements(original) if len(run) >= 3)
        start = run[0][0]
        self.assertEqual(original.decisions[start][1], False)
        flipped = versus_rollout(
            controller, 1000, 0.0, 1.0, override=(start, True), record_sends=True
        )
        # Identical before the flipped tick: same decisions and rewards.
        self.assertEqual(
            {t: d for t, d in original.decisions.items() if t < start},
            {t: d for t, d in flipped.decisions.items() if t < start},
        )
        self.assertEqual(original.rewards[:start + 1], flipped.rewards[:start + 1])
        flipped_run = next(r for r in announcements(flipped) if r[0][0] == start)
        self.assertGreaterEqual(len(flipped_run), 2)
        self.assertTrue(all(sent for _, sent in flipped_run))
        # Only the first tick of the announcement is a decision.
        self.assertEqual([t for t, _ in flipped_run if t in flipped.decisions], [start])
        # The agent's next announcement is a fresh decision at the exploration
        # rate, so it stays silent.
        sender = flipped.sends[start][0]
        later = [r for r in announcements(flipped) if r[0][0] > flipped_run[-1][0]
                 and flipped.sends[r[0][0]][0] == sender]
        self.assertTrue(later)
        self.assertFalse(any(sent for _, sent in later[0]))

    def test_per_tick_decisions_are_every_eligible_tick(self):
        trajectory = versus_rollout(
            _controller(), 1000, 0.5, 1.0, decision="tick", record_sends=True
        )
        eligible = {tick for tick, entry in trajectory.sends.items() if entry[2]}
        self.assertEqual(set(trajectory.decisions), eligible)
        announced = versus_rollout(_controller(), 1000, 0.5, 1.0, record_sends=True)
        self.assertLess(
            len(announced.decisions), sum(entry[2] for entry in announced.sends.values())
        )

    @staticmethod
    def inputs():
        from learned import LINEAR_INPUTS

        return tuple(float(name == "task=fetch_dish") for name in LINEAR_INPUTS)

    def replay(self):
        # Silence earns 20. Sending earns 21 but the announcement repeats,
        # sending three messages before the episode ends.
        silence = Rollout({0: (FEATURES, False, self.inputs())}, [0, 0, 20])
        silence.messages = [0, 0, 0]
        send = Rollout({0: (FEATURES, True, self.inputs())}, [0, 0, 21])
        send.messages = [1, 1, 1]
        return [(0, FEATURES, silence, send)]

    def test_announcement_targets_charge_every_message(self):
        (probe,) = next(iter(probes_from_replays(self.replay(), 0.5).values()))
        self.assertEqual(probe.send.rewards, ((0, -0.5), (1, -0.5), (2, 20.5)))
        self.assertEqual(probe.silence.rewards, ((2, 20),))
        (raw,) = next(iter(probes_from_replays(self.replay()).values()))
        self.assertEqual(raw.send.rewards, ((2, 21),))

    @patch("learned.send_features", return_value=FEATURES)
    def test_per_tick_fit_charges_once_and_announcement_fit_per_message(self, _):
        start = SimpleNamespace(timestep=0)
        # Per tick: 21 - 0.5 > 20, so send. Per announcement: 21 - 1.5 < 20.
        self.assertTrue(fit_versus_policy(self.replay(), 0.5, "tick")(None, start, 0, None))
        self.assertFalse(
            fit_versus_policy(self.replay(), 0.5, "announcement")(None, start, 0, None)
        )
        self.assertTrue(fit_versus_policy(self.replay(), 0.0, "announcement")(None, start, 0, None))

    def test_gate_e_charges_cost_the_same_way(self):
        start = SimpleNamespace(timestep=0)
        with patch("learned.linear_inputs", return_value=self.inputs()):
            for cost, decision, sends in (
                (0.5, "tick", True),
                (0.5, "announcement", False),
                (0.0, "announcement", True),
            ):
                policy = fit_versus_policy(self.replay(), cost, decision, linear=True)
                self.assertEqual(policy(None, start, 0, None), sends, (cost, decision))
                self.assertIn("teammate_holds=soup", policy.weights["send"])

    def test_rollouts_record_gate_e_inputs(self):
        from learned import LINEAR_INPUTS

        trajectory = versus_rollout(_controller(), 1000, 0.5, 0.5)
        self.assertTrue(trajectory.decisions)
        for _, _, inputs in trajectory.decisions.values():
            self.assertEqual(len(inputs), len(LINEAR_INPUTS))

    def test_adjusted_reward_charges_each_message(self):
        condition = {"episodes": [{"seed": 1, "own_return": 100, "messages_sent": 40}]}
        self.assertEqual(by_seed(condition, "own_adjusted", 0.25), {1: 90.0})
        self.assertEqual(by_seed(condition, "own_return"), {1: 100})


if __name__ == "__main__":
    unittest.main()

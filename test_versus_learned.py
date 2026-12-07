import unittest
from multiprocessing import Pool

from learned import send_features
from versus import _controller, run_versus_episode
from versus_learned import by_seed, collect_versus_probes, versus_rollout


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
        self.assertTrue(all(sent for _, sent in trajectory.decisions.values()))

    def test_probes_do_not_depend_on_the_pool(self):
        seeds = range(1000, 1003)
        serial = collect_versus_probes(1.0, seeds)
        with Pool(2) as pool:
            parallel = collect_versus_probes(1.0, seeds, pool=pool)
        self.assertEqual(dict(serial), dict(parallel))
        self.assertTrue(serial)

    def test_adjusted_reward_charges_each_message(self):
        condition = {"episodes": [{"seed": 1, "own_return": 100, "messages_sent": 40}]}
        self.assertEqual(by_seed(condition, "own_adjusted", 0.25), {1: 90.0})
        self.assertEqual(by_seed(condition, "own_return"), {1: 100})


if __name__ == "__main__":
    unittest.main()

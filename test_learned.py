import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments import (
    compare_metric,
    compare_paired,
    learned_checks,
    compare_rewards,
    eligible_random_policy,
    gate_and_matched_random,
    iqm,
    match_message_budget,
    summarize,
)
from learned import Outcome, Probe, Rollout, fit_send_policy, time_bin
from pilot import HORIZON, Intent


class SendPolicyTests(unittest.TestCase):
    @patch("learned.competition_distances", return_value=(1, 1))
    def test_bellman_target_uses_greedy_successor_and_remaining_time(self, _):
        intent = Intent("fetch_dish", (0, 0))
        start = (intent.task, 1, 0)
        successor = ("plate_soup", 1, 0)
        no_reward = Outcome(3, None, ())
        probes = {
            (time_bin(3), start): [
                Probe(3, no_reward, Outcome(1, successor, ()))
            ],
            (time_bin(2), successor): [
                Probe(2, no_reward, Outcome(2, None, ((1, 2),)))
            ],
        }
        early = SimpleNamespace(timestep=HORIZON - 3)
        penultimate = SimpleNamespace(timestep=HORIZON - 2)
        final = SimpleNamespace(timestep=HORIZON - 1)

        low_cost = fit_send_policy(probes, 0.5)
        self.assertTrue(low_cost(None, early, 0, intent))
        self.assertFalse(low_cost(None, penultimate, 0, intent))
        self.assertFalse(low_cost(None, final, 0, intent))
        self.assertFalse(fit_send_policy(probes, 1.0)(None, early, 0, intent))

    def test_terminal_reward_includes_last_tick_and_censors_later_rewards(self):
        terminal = Outcome(3, None, ((1, 4), (2, 7)))
        probe = Probe(3, terminal, terminal)
        self.assertEqual(terminal.target(None, 2), 4)
        self.assertEqual(terminal.target(None, 3), 11)
        self.assertFalse(probe.covers(4))

    def test_replay_stops_before_the_next_eligible_action(self):
        start = ("fetch_dish", 1, 0)
        successor = ("plate_soup", 1, 0)
        rollout = Rollout(
            {1: (start, True, (0.1,)), 3: (successor, False, (0.3,))}, [8, 2, 3, 5, 7]
        )
        # The successor's linear-gate inputs travel with it.
        self.assertEqual(
            rollout.outcome(1), Outcome(2, successor, ((0, 2), (1, 3)), (0.3,))
        )
        self.assertEqual(rollout.outcome(3), Outcome(2, None, ((0, 5), (1, 7))))

    @patch("learned.competition_distances", side_effect=[(1, 1), None])
    def test_random_baseline_uses_the_same_eligibility(self, _):
        send = eligible_random_policy(1.0)(10, 0)
        intent = Intent("fetch_dish", (0, 0))
        before_end = SimpleNamespace(timestep=HORIZON - 2)
        final = SimpleNamespace(timestep=HORIZON - 1)
        self.assertTrue(send(None, before_end, 0, intent))
        self.assertFalse(send(None, before_end, 0, intent))
        self.assertFalse(send(None, final, 0, intent))

    def test_random_baseline_matches_calibration_message_budget(self):
        self.assertEqual(match_message_budget(lambda rate: 40 * rate, 15), (0.375, 15))
        self.assertEqual(match_message_budget(lambda rate: 40 * rate, 40), (1.0, 40))
        self.assertEqual(match_message_budget(lambda rate: 40 * rate, 0), (0.0, 0.0))

    def test_budget_match_resolves_low_message_counts(self):
        # Asymmetric Advantages sends about 170 messages per unit rate; a
        # 3-message target needs a rate near 0.018, which 1/256 steps miss.
        rate, matched = match_message_budget(lambda rate: 170 * rate, 3.0)
        self.assertLess(abs(matched - 3.0), 0.05)

    def test_random_gate_targets_the_held_out_message_count(self):
        # The fitted gate sends 6 messages on held-out seeds and 4 on
        # calibration seeds; the random gate must match the 6, using rates
        # measured on calibration seeds only.
        from experiments import CALIBRATION_SEEDS, HELD_OUT_SEEDS

        gate_seeds = []

        def fake_evaluate(controller, seeds, make_policy, repeats=1):
            gate_seeds.append(seeds)
            sent = 6.0 if seeds == HELD_OUT_SEEDS else 4.0
            return {"means": {"messages_sent": sent}}

        measured = []

        def messages_at_rate(rate):
            measured.append(rate)
            return 40 * rate

        with patch("experiments.evaluate", side_effect=fake_evaluate):
            _, _, rate, target, matched = gate_and_matched_random(
                None, object(), messages_at_rate
            )
        self.assertEqual(target, 6.0)
        self.assertAlmostEqual(matched, 6.0, places=1)
        self.assertNotIn(CALIBRATION_SEEDS, gate_seeds)
        self.assertTrue(measured)


class LinearGateTests(unittest.TestCase):
    """Approximate Q-learning gate (fit_linear_send_policy)."""

    @staticmethod
    def inputs(**set_to_one):
        from learned import LINEAR_INPUTS

        return tuple(float(name in set_to_one) for name in LINEAR_INPUTS)

    def test_learns_from_inputs_when_sending_pays(self):
        from learned import fit_linear_send_policy

        crossing = self.inputs(**{"task=fetch_dish": 1, "path_through_teammate": 1})
        clear = self.inputs(**{"task=fetch_dish": 1})
        # Sending earns 10 when the paths cross and nothing otherwise.
        probes = {
            "crossing": [
                Probe(100, Outcome(1, None, ()), Outcome(1, None, ((0, 10),)), crossing)
            ]
            * 200,
            "clear": [Probe(100, Outcome(1, None, ()), Outcome(1, None, ()), clear)]
            * 200,
        }
        policy = fit_linear_send_policy(probes, 1.0)
        self.assertTrue(policy.fit_stats["converged"])
        state = SimpleNamespace(timestep=HORIZON - 100)
        with patch("learned.linear_inputs", return_value=crossing):
            self.assertTrue(policy(None, state, 0, Intent("fetch_dish", (0, 0))))
        with patch("learned.linear_inputs", return_value=clear):
            self.assertFalse(policy(None, state, 0, Intent("fetch_dish", (0, 0))))

    def test_bootstraps_value_from_the_next_decision(self):
        from learned import fit_linear_send_policy, linear_row

        first = self.inputs(**{"task=fetch_dish": 1})
        later = self.inputs(**{"task=plate_soup": 1})
        probes = {
            # Staying silent leads to a later decision where silence earns 5.
            # Sending earns nothing and ends the chain.
            "first": [
                Probe(10, Outcome(2, ("x",), (), later), Outcome(2, None, ()), first)
            ]
            * 200,
            "later": [Probe(8, Outcome(1, None, ((0, 5),)), Outcome(1, None, ()), later)]
            * 200,
        }
        policy = fit_linear_send_policy(probes, 0.0)
        row = linear_row(first, 10)
        weights = policy.weights
        q_silent = sum(
            value * weights["silent"][name]
            for value, name in zip(row, weights["silent"])
        )
        self.assertAlmostEqual(q_silent, 5.0, delta=0.5)
        state = SimpleNamespace(timestep=HORIZON - 10)
        with patch("learned.linear_inputs", return_value=first):
            self.assertFalse(policy(None, state, 0, Intent("fetch_dish", (0, 0))))

    def test_no_probes_never_sends(self):
        from learned import fit_linear_send_policy

        policy = fit_linear_send_policy({}, 0.0)
        self.assertFalse(policy(None, SimpleNamespace(timestep=0), 0, None))


class LinearInputLayoutTests(unittest.TestCase):
    """Gate E's inputs follow the kitchen and the receiver (linear_input_names)."""

    @staticmethod
    def recorded_inputs(controller, seed=0):
        """Every linear_inputs tuple from one always-send episode."""
        from learned import linear_inputs
        from pilot import run_episode

        recorded = []

        def send(controller, state, sender, intent):
            inputs = linear_inputs(controller, state, sender, intent)
            if inputs is not None:
                recorded.append(inputs)
            return True

        run_episode(controller, seed, send)
        return recorded

    def test_onion_kitchen_keeps_the_original_inputs(self):
        from learned import LINEAR_INPUTS, linear_input_names
        from pilot import make_controller

        controller = make_controller("cramped_room")
        self.assertEqual(linear_input_names(controller), LINEAR_INPUTS)
        recorded = self.recorded_inputs(controller)
        self.assertTrue(recorded)
        self.assertTrue(all(len(inputs) == len(LINEAR_INPUTS) for inputs in recorded))

    def test_two_recipe_watching_kitchen_adds_recipe_and_visibility_inputs(self):
        from learned import (
            LINEAR_INPUTS,
            RECIPE_INPUTS,
            VISIBILITY_INPUTS,
            linear_input_names,
        )
        from pilot import make_controller

        controller = make_controller(
            "two_recipe", observe=True, observe_level="view", view_range=1
        )
        names = linear_input_names(controller)
        self.assertIn("task=fetch_tomato", names)
        self.assertIn("teammate_holds=tomato", names)
        self.assertEqual(names[-7:], (*RECIPE_INPUTS, *VISIBILITY_INPUTS))
        self.assertEqual(len(names), len(LINEAR_INPUTS) + 4 + 1 + 7)
        recorded = self.recorded_inputs(controller)
        self.assertTrue(recorded)
        self.assertTrue(all(len(inputs) == len(names) for inputs in recorded))
        # At most one task is set (a recipe-only conflict, such as adding to
        # a pot, has none) and exactly one held item.
        tasks = [i for i, name in enumerate(names) if name.startswith("task=")]
        held = [i for i, name in enumerate(names) if name.startswith("teammate_holds=")]
        for inputs in recorded:
            self.assertLessEqual(sum(inputs[i] for i in tasks), 1.0)
            self.assertEqual(sum(inputs[i] for i in held), 1.0)
        # The tomato inputs, the recipe and the view flag vary in the episode.
        for name in ("task=fetch_tomato", "recipe=onion", "in_view"):
            values = {inputs[names.index(name)] for inputs in recorded}
            self.assertEqual(values, {0.0, 1.0}, name)

    def test_fit_rejects_names_of_another_kitchen(self):
        from learned import fit_linear_send_policy

        probe = Probe(10, Outcome(1, None, ()), Outcome(1, None, ()), (1.0, 0.0))
        with self.assertRaises(ValueError):
            fit_linear_send_policy({"x": [probe]}, 0.0)
        policy = fit_linear_send_policy({"x": [probe]}, 0.0, names=("a", "b"))
        self.assertEqual(
            list(policy.weights["send"]), ["a", "b", "time_left", "time_left_squared", "bias"]
        )


class LearnedCheckTests(unittest.TestCase):
    def test_flags_cost_zero_shortfall_and_budget_drift(self):
        def row(cost, difference, learned, random):
            return {
                "message_cost": cost,
                "comparisons": {
                    "learned_vs_conflict_rule": {
                        "iqm_difference": difference,
                        "iqm_difference_95_percent_interval": [difference, difference],
                    }
                },
                "learned": {"means": {"messages_sent": learned}},
                "random_matched_to_learned": {"means": {"messages_sent": random}},
            }

        checks = learned_checks([row(0, -1.0, 10, 10.4), row(0.5, 3.0, 4, 5)])
        self.assertFalse(checks["cost_zero_learned_minus_conflict_rule"]["passes"])
        budgets = checks["held_out_message_budget"]
        self.assertTrue(budgets[0]["passes"])
        self.assertFalse(budgets[1]["passes"])
        self.assertTrue(learned_checks([row(0, 0.0, 0, 0)])[
            "cost_zero_learned_minus_conflict_rule"
        ]["passes"])


class UnseenSuccessorTests(unittest.TestCase):
    @patch("learned.competition_distances", return_value=(1, 1))
    def test_unseen_successor_bootstraps_from_time_baseline(self, _):
        intent = Intent("fetch_dish", (0, 0))
        start = (intent.task, 1, 0)
        other = ("plate_soup", 1, 0)
        never_fitted = ("start_soup", 1, 0)
        probes = {
            # Sending leads to a successor that no probe ever fits.
            (time_bin(3), start): [
                Probe(3, Outcome(3, None, ()), Outcome(1, never_fitted, ()))
            ],
            # Another state at t = 2 earns 5 if silent.
            (time_bin(2), other): [
                Probe(2, Outcome(2, None, ((0, 5),)), Outcome(2, None, ()))
            ],
        }
        # At t = 2 the silent targets are 0 (start) and 5 (other), so the
        # baseline is 2.5. The send branch at t = 3 bootstraps from it
        # instead of 0, so Q(send) = 2.5 - cost against Q(silent) = 0.
        early = SimpleNamespace(timestep=HORIZON - 3)
        cheap = fit_send_policy(probes, 1.0)
        self.assertTrue(cheap(None, early, 0, intent))
        self.assertFalse(fit_send_policy(probes, 3.0)(None, early, 0, intent))
        self.assertEqual(
            cheap.fit_stats,
            {"bootstraps_unseen": 1, "bootstraps_unseen_without_baseline": 0},
        )


class StatisticsTests(unittest.TestCase):
    def test_iqm_trims_a_quarter_from_each_end(self):
        self.assertEqual(iqm([100, 1, 2, 3, 4, 5, 6, -100]), 3.5)
        # floor(10 / 4) = 2 values are dropped from each end, as in trim_mean.
        self.assertEqual(iqm(range(10)), 4.5)
        self.assertEqual(iqm([7]), 7)

    def test_summary_interval_brackets_the_iqm(self):
        summary = summarize({seed: float(seed % 7) for seed in range(48)})
        low, high = summary["iqm_95_percent_interval"]
        self.assertLessEqual(low, summary["iqm"])
        self.assertLessEqual(summary["iqm"], high)

    def test_comparison_charges_message_cost_per_seed(self):
        def condition(rewards, messages):
            return {
                "episodes": [
                    {"seed": seed, "team_return": reward, "messages_sent": sent}
                    for seed, (reward, sent) in enumerate(zip(rewards, messages))
                ]
            }

        policy = condition([10, 10, 10, 10], [4, 4, 4, 4])
        reference = condition([8, 8, 8, 8], [0, 0, 0, 0])
        free = compare_rewards(policy, reference)
        self.assertEqual(free["iqm_difference"], 2)
        self.assertEqual(free["iqm_difference_95_percent_interval"], [2, 2])
        self.assertEqual(compare_rewards(policy, reference, 1.0)["iqm_difference"], -2)
        with self.assertRaises(ValueError):
            compare_rewards(policy, condition([1], [0]))

    def test_metric_comparison_pairs_counts_by_seed(self):
        def condition(counts):
            return {
                "episodes": [
                    {"seed": seed, "blocked_moves": count}
                    for seed, count in enumerate(counts)
                ]
            }

        # Every seed has one fewer blocked move, so every resample differs by -1.
        result = compare_metric(condition([3, 5, 9, 4]), condition([4, 6, 10, 5]), "blocked_moves")
        self.assertEqual(result["iqm_difference"], -1)
        self.assertEqual(result["iqm_difference_95_percent_interval"], [-1, -1])
        self.assertEqual(result["mean_difference"], -1)
        repeated = {"episodes": [{"seed": 0, "blocked_moves": 1}] * 2}
        with self.assertRaises(ValueError):
            compare_metric(repeated, repeated, "blocked_moves")


class CounterHandoffTests(unittest.TestCase):
    """Split kitchens need counter handoffs; shared kitchens must not use them."""

    @classmethod
    def setUpClass(cls):
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

        from pilot import Controller

        cls.forced = Controller(OvercookedGridworld.from_layout_name("forced_coordination"))
        cls.cramped = Controller(OvercookedGridworld.from_layout_name("cramped_room"))

    def test_forced_coordination_delivers_through_counter(self):
        from pilot import always_send, conflict_rule, run_episode, silent

        quiet, _ = run_episode(self.forced, 0, silent)
        self.assertGreater(quiet.completed_orders, 0)
        # The two halves never compete for a target, so the conflict rule
        # stays silent and messages cannot change the outcome.
        rule, _ = run_episode(self.forced, 0, conflict_rule)
        loud, _ = run_episode(self.forced, 0, always_send)
        self.assertEqual(rule.messages_sent, 0)
        self.assertEqual(loud.team_return, quiet.team_return)

    def test_handoffs_unused_when_every_target_is_reachable(self):
        from pilot import run_episode, silent

        seen = []
        original = self.cramped.handoffs

        def record(*args):
            options = list(original(*args))
            seen.extend(options)
            return iter(options)

        with patch.object(self.cramped, "handoffs", side_effect=record):
            run_episode(self.cramped, 0, silent)
        self.assertEqual(seen, [])


class ControllerVariantTests(unittest.TestCase):
    """The set_down and fetch_limit options close the freezes when enabled."""

    def test_options_remove_dish_freezes(self):
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

        from diagnostics import frozen_with_item
        from pilot import Controller, silent

        mdp = OvercookedGridworld.from_layout_name("asymmetric_advantages")
        seeds = range(2000, 2004)
        default = frozen_with_item(Controller(mdp), seeds, silent)
        fixed = frozen_with_item(
            Controller(mdp, set_down=True, fetch_limit=True), seeds, silent
        )
        self.assertGreater(default["frozen_share"]["dish"], 0.1)
        self.assertEqual(fixed["frozen_share"]["dish"], 0)


class RouteAroundTests(unittest.TestCase):
    """route_around only changes movement, and only when a message is sent."""

    @classmethod
    def setUpClass(cls):
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

        from pilot import Controller

        mdp = OvercookedGridworld.from_layout_name("coordination_ring")
        cls.default = Controller(mdp)
        cls.around = Controller(mdp, route_around=True)

    def test_off_by_default_and_silent_episodes_unchanged(self):
        from pilot import run_episode, silent

        self.assertFalse(self.default.route_around)
        for seed in range(2000, 2004):
            self.assertEqual(
                run_episode(self.default, seed, silent)[0],
                run_episode(self.around, seed, silent)[0],
            )

    def test_route_avoids_listed_tiles(self):
        from pilot import Controller

        controller = self.around
        start = next(iter(sorted(controller.floor)))
        target = controller.mdp.get_serving_locations()[0]
        path = controller.path_tiles(start, target)
        self.assertTrue(path)
        self.assertNotIn(start, path)
        steps, _ = controller.route(start, (0, -1), target, None, Controller.ROUTE_DIRECTIONS)
        detour = controller.route(
            start, (0, -1), target, None, Controller.ROUTE_DIRECTIONS, path
        )
        # With the whole shortest path blocked, a route is longer or absent.
        self.assertTrue(detour is None or detour[0] > steps)

    def test_messages_reduce_blocked_moves_on_coordination_ring(self):
        from pilot import always_send, run_episode

        seeds = range(2000, 2008)
        default = sum(run_episode(self.default, s, always_send)[0].blocked_moves for s in seeds)
        around = sum(run_episode(self.around, s, always_send)[0].blocked_moves for s in seeds)
        self.assertLess(around, default)


class PrimaryTestTests(unittest.TestCase):
    def test_holm_adjusts_in_input_order_and_stays_monotone(self):
        from primary import holm

        adjusted = holm([0.01, 0.04, 0.03])
        for value, expected in zip(adjusted, [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(value, expected)
        self.assertEqual(holm([0.5, 0.9]), [1.0, 1.0])

    def test_bootstrap_p_value_for_no_and_clear_differences(self):
        from primary import P_VALUE_RESAMPLES, paired_bootstrap

        baseline = {seed: float(seed % 7) for seed in range(40)}
        same = paired_bootstrap(baseline, baseline)
        self.assertEqual(same["p_value"], 1.0)
        shifted = paired_bootstrap({s: v + 10 for s, v in baseline.items()}, baseline)
        self.assertEqual(shifted["p_value"], 2 / P_VALUE_RESAMPLES)
        self.assertAlmostEqual(shifted["iqm_difference"], 10)

    def test_interval_matches_the_readme_comparison(self):
        from primary import paired_bootstrap

        trial = {seed: float((seed * 13) % 11) for seed in range(30)}
        baseline = {seed: float((seed * 7) % 5) for seed in range(30)}
        reported = compare_paired(trial, baseline)
        ours = paired_bootstrap(trial, baseline)
        self.assertEqual(
            ours["iqm_difference_95_percent_interval"],
            reported["iqm_difference_95_percent_interval"],
        )

    @staticmethod
    def condition(orders, messages):
        return {
            "means": {"messages_sent": float(messages)},
            "episodes": [
                {"seed": seed, "completed_orders": value, "own_orders": value}
                for seed, value in enumerate(orders)
            ],
        }

    def test_new_design_families_test_orders_and_skip_missing_gates(self):
        from primary import primary_tests

        better = self.condition([3, 4, 5, 4] * 5, 9)
        worse = self.condition([1, 2, 1, 2] * 5, 9)
        row = {
            "message_cost": 0.5,
            "learned": better,
            "random_matched_to_learned": worse,
        }
        kitchens = {"layouts": {"two_recipe": {"cost_sweep": [row]}}}
        family = primary_tests(kitchens, "kitchen-sweep")
        self.assertEqual(family["metric"], "completed_orders")
        # No Gate E in this row, so only gate D is tested.
        self.assertEqual(family["family_size"], 1)
        self.assertGreater(family["tests"][0]["iqm_difference"], 0)

        versus = {
            "sweep": [
                {
                    "leak_rate": 1.0,
                    "message_cost": 0.5,
                    "conditions": {
                        "learned": better,
                        "random_matched_to_learned": better,
                        "learned_linear": better,
                        "random_matched_to_learned_linear": worse,
                    },
                }
            ]
        }
        family = primary_tests(versus, "versus")
        self.assertEqual(
            [(t["gate"], t["leak_rate"]) for t in family["tests"]],
            [("learned", 1.0), ("learned_linear", 1.0)],
        )
        self.assertEqual(family["tests"][0]["p_value"], 1.0)

    def test_level_family_reads_string_seed_keys(self):
        from primary import primary_tests

        def per_seed(orders, messages):
            return {
                "completed_orders": {str(s): v for s, v in enumerate(orders)},
                "messages_sent": {str(s): messages for s in range(len(orders))},
            }

        row = {
            "message_cost": 0.0,
            "per_seed": {
                "learned": per_seed([2, 3] * 10, 4),
                "random_matched_to_learned": per_seed([2, 3] * 10, 5),
            },
        }
        family = primary_tests({"results": {"view_1": {"cost_sweep": [row]}}}, "gate-visibility")
        test = family["tests"][0]
        self.assertEqual((test["layout"], test["gate_messages"], test["random_messages"]), ("view_1", 4, 5))
        self.assertEqual(test["iqm_difference"], 0)


if __name__ == "__main__":
    unittest.main()

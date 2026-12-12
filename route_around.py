"""Test whether messages can reduce blocked moves, not just duplicate commitments.

With the committed controller, a message only changes which task the
receiver picks (see Controller._options). This script turns on the
Controller option ``route_around``: a receiver that keeps its task after a
message steps off the sender's announced path when a short detour exists.
It reruns silent, always-send and the heuristic on the held-out seeds with
the option off and on, and reports reward and blocked moves. Silent sends no
messages, so it is the same either way and serves as a check. It does not
refit the learned gates. Exploratory: the committed results keep the option
off.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from experiments import (
    EXPERIMENT_LAYOUTS,
    HELD_OUT_SEEDS,
    compare_metric,
    compare_rewards,
    evaluate,
    summarize,
)
from pilot import Controller, always_send, conflict_rule, silent

CONDITIONS = (("silent", silent), ("always_send", always_send), ("conflict_rule", conflict_rule))
METRICS = ("team_return", "blocked_moves", "duplicate_commitments")


def route_around_layout(layout, seeds=HELD_OUT_SEEDS):
    """Evaluate every condition on one layout with route_around off and on."""
    mdp = OvercookedGridworld.from_layout_name(layout)
    runs = {}
    for route_around in (False, True):
        controller = Controller(mdp, route_around=route_around)
        runs[route_around] = {
            label: evaluate(controller, seeds, lambda *_, policy=policy: policy)
            for label, policy in CONDITIONS
        }
    if runs[False]["silent"]["episodes"] != runs[True]["silent"]["episodes"]:
        raise AssertionError("route_around changed an episode with no messages")
    off, on = runs[False], runs[True]
    return {
        "summaries": {
            f"route_around={route_around}": {
                label: {
                    metric: summarize({e["seed"]: e[metric] for e in condition["episodes"]})
                    for metric in METRICS
                }
                for label, condition in conditions.items()
            }
            for route_around, conditions in runs.items()
        },
        # Does routing around the sender's path help, for each gate that sends?
        "on_vs_off": {
            label: {
                "team_return": compare_rewards(on[label], off[label]),
                "blocked_moves": compare_metric(on[label], off[label], "blocked_moves"),
            }
            for label in ("always_send", "conflict_rule")
        },
        # The heuristic's effect over silence, with the option off and on.
        "conflict_rule_vs_silent": {
            f"route_around={route_around}": {
                "team_return": compare_rewards(conditions["conflict_rule"], conditions["silent"]),
                "blocked_moves": compare_metric(
                    conditions["conflict_rule"], conditions["silent"], "blocked_moves"
                ),
            }
            for route_around, conditions in runs.items()
        },
    }


def run_route_around(workers=1, layouts=EXPERIMENT_LAYOUTS):
    with Pool(workers) as pool:
        per_layout = pool.map(route_around_layout, layouts)
    return {
        "evaluation_seeds": list(HELD_OUT_SEEDS),
        "route_around_slack": Controller.ROUTE_AROUND_SLACK,
        "layouts": dict(zip(layouts, per_layout)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    parser.add_argument("--workers", type=int, default=1, help="Layouts run in parallel.")
    parser.add_argument("--layouts", nargs="+", default=list(EXPERIMENT_LAYOUTS))
    args = parser.parse_args()
    output = json.dumps(run_route_around(args.workers, tuple(args.layouts)), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

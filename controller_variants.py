"""Compare the communication results under controller variants.

The committed results use the controller with both options off. This script
reruns silent, always-send and the heuristic on the held-out seeds with each
combination of the Controller options ``set_down`` and ``fetch_limit``, and
reports reward, the heuristic's paired gain over silence, and how often
agents freeze holding an item. It does not refit the learned gate.
"""

import argparse
import json
from itertools import product
from pathlib import Path

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from diagnostics import frozen_with_item
from experiments import EXPERIMENT_LAYOUTS, HELD_OUT_SEEDS, compare_rewards, summarize
from pilot import Controller, always_send, conflict_rule, run_episode, silent

CONDITIONS = (("silent", silent), ("always_send", always_send), ("conflict_rule", conflict_rule))


def evaluate(controller, policy):
    """One episode per held-out seed, in the format compare_rewards reads."""
    episodes = []
    for seed in HELD_OUT_SEEDS:
        metrics, _ = run_episode(controller, seed, policy)
        episodes.append({"seed": seed, **vars(metrics)})
    return {"episodes": episodes}


def run_variants():
    results = {"evaluation_seeds": list(HELD_OUT_SEEDS), "variants": {}}
    for set_down, fetch_limit in product((False, True), repeat=2):
        name = f"set_down={set_down},fetch_limit={fetch_limit}"
        layouts = {}
        for layout in EXPERIMENT_LAYOUTS:
            mdp = OvercookedGridworld.from_layout_name(layout)
            controller = Controller(mdp, set_down=set_down, fetch_limit=fetch_limit)
            conditions = {label: evaluate(controller, policy) for label, policy in CONDITIONS}
            layouts[layout] = {
                "team_return": {
                    label: summarize({e["seed"]: e["team_return"] for e in c["episodes"]})
                    for label, c in conditions.items()
                },
                "conflict_rule_vs_silent": compare_rewards(
                    conditions["conflict_rule"], conditions["silent"]
                ),
                "frozen": {
                    label: frozen_with_item(controller, HELD_OUT_SEEDS, policy)["frozen_share"]
                    for label, policy in CONDITIONS
                    if label != "always_send"
                },
            }
        results["variants"][name] = layouts
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    args = parser.parse_args()
    output = json.dumps(run_variants(), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

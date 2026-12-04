"""Measure how often an agent freezes holding an item it cannot use.

The scripted controller has no task for putting an item down. An agent that
holds a dish while no pot is cooking or ready, or an onion while every pot
is full or cooking, has no candidate task, so it stands still until the
kitchen changes. This script counts those decisions by held item, and which
agent delivers the soups, for the silent and heuristic gates on the
held-out seeds. It changes no results. It only wraps Controller.decide to
observe it.
"""

import argparse
import json
from pathlib import Path

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from experiments import EXPERIMENT_LAYOUTS, HELD_OUT_SEEDS
from pilot import HORIZON, Controller, conflict_rule, run_episode, silent


# Items an agent can be left holding with no task.
FROZEN_ITEMS = ("dish", "onion")


def frozen_with_item(controller, seeds, policy):
    """Share of agent decisions frozen holding each item, and deliveries by agent."""
    frozen = dict.fromkeys(FROZEN_ITEMS, 0)
    deliveries = [0, 0]
    decide = controller.decide

    def observe(state, index, directions, message=None, back_off=()):
        nonlocal frozen
        intent, action = decide(state, index, directions, message, back_off)
        player = state.players[index]
        # Back-off steps are collision recovery, not a missing task.
        if (
            intent is None
            and not back_off
            and player.has_object()
            and player.get_object().name in frozen
        ):
            frozen[player.get_object().name] += 1
        if intent is not None and intent.task == "deliver_soup" and action == "interact":
            deliveries[index] += 1
        return intent, action

    controller.decide = observe
    try:
        for seed in seeds:
            run_episode(controller, seed, policy)
    finally:
        controller.decide = decide
    # Two agents decide on every tick.
    decisions = 2 * HORIZON * len(seeds)
    return {
        "frozen_share": {item: count / decisions for item, count in frozen.items()},
        "deliveries_by_agent": deliveries,
    }


def run_diagnostics():
    results = {"evaluation_seeds": list(HELD_OUT_SEEDS), "layouts": {}}
    for layout in EXPERIMENT_LAYOUTS:
        controller = Controller(OvercookedGridworld.from_layout_name(layout))
        results["layouts"][layout] = {
            name: frozen_with_item(controller, HELD_OUT_SEEDS, policy)
            for name, policy in (("silent", silent), ("conflict_rule", conflict_rule))
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to this file.")
    args = parser.parse_args()
    output = json.dumps(run_diagnostics(), indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()

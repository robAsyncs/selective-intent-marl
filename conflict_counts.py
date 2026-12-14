"""Count conflicts per game under each controller variant.

A conflict is a tick where a message could change the receiver's choice. The
heuristic sends at every conflict, so its messages per game count the
conflicts. This script runs silent and the heuristic on the held-out seeds
under each combination of the Controller options ``set_down`` and
``fetch_limit``, and reports conflicts per game, duplicate commitments with
and without messages, and orders with and without messages. Exploratory: the
committed results keep both options off.
"""

import argparse
import json
from itertools import product
from multiprocessing import Pool
from pathlib import Path

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from experiments import EXPERIMENT_LAYOUTS, HELD_OUT_SEEDS, compare_paired, mean
from pilot import Controller, conflict_rule, run_episode, silent

VARIANTS = tuple(product((False, True), repeat=2))
METRICS = ("messages_sent", "duplicate_commitments", "completed_orders")


def per_seed(controller, policy, metric_names=METRICS):
    rows = {name: {} for name in metric_names}
    for seed in HELD_OUT_SEEDS:
        metrics, _ = run_episode(controller, seed, policy)
        for name in metric_names:
            rows[name][seed] = getattr(metrics, name)
    return rows


def count_layout(task):
    layout, set_down, fetch_limit = task
    controller = Controller(
        OvercookedGridworld.from_layout_name(layout), set_down=set_down, fetch_limit=fetch_limit
    )
    quiet, talk = per_seed(controller, silent), per_seed(controller, conflict_rule)
    orders = compare_paired(talk["completed_orders"], quiet["completed_orders"])
    return {
        "conflicts_per_game": mean(talk["messages_sent"].values()),
        "duplicate_commitments": {
            "silent": mean(quiet["duplicate_commitments"].values()),
            "conflict_rule": mean(talk["duplicate_commitments"].values()),
        },
        "orders": {
            "silent": mean(quiet["completed_orders"].values()),
            "conflict_rule": mean(talk["completed_orders"].values()),
            "conflict_rule_minus_silent": orders["mean_difference"],
            "conflict_rule_minus_silent_95_percent_interval": orders[
                "mean_difference_95_percent_interval"
            ],
        },
    }


def run(workers):
    tasks = [(layout, s, f) for s, f in VARIANTS for layout in EXPERIMENT_LAYOUTS]
    with Pool(workers) as pool:
        counts = pool.map(count_layout, tasks)
    results = {"evaluation_seeds": list(HELD_OUT_SEEDS), "variants": {}}
    for (layout, s, f), value in zip(tasks, counts):
        results["variants"].setdefault(f"set_down={s},fetch_limit={f}", {})[layout] = value
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("conflict-counts-results.json"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.workers), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

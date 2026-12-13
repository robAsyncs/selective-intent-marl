"""Run the full CACL pipeline: train gates -> evaluate all conditions -> analyse.

    ../.venv/bin/python main.py            # full run (a few minutes on a laptop CPU)
    ../.venv/bin/python main.py --quick    # smoke test
"""
import argparse
import subprocess
import sys

COSTS = ["0", "0.5", "1", "2", "4"]


def run(*args: str):
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    cf_eps, td_eps, seeds = ("6", "10", "5") if a.quick else ("60", "100", "20")

    if not a.skip_train:
        run("cacl.train_gate", "--mode", "counterfactual", "--episodes", cf_eps, "--costs", *COSTS)
        run("cacl.train_gate", "--mode", "td", "--episodes", td_eps, "--costs", *COSTS)
    run("cacl.run_experiments", "--seeds", seeds, "--modes", "counterfactual", "td", "--costs", *COSTS)
    run("cacl.analysis", "--costs", *COSTS)


if __name__ == "__main__":
    main()

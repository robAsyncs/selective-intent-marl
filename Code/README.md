# CACL: learning when to communicate in Overcooked-AI

Two Overcooked agents keep their intended task private and decide, at every step, whether
to announce it. We compare **never**, **always** (full sequential communication),
a **heuristic** conflict-aware gate, and a **learned** gate trained with approximate
Q-learning under a per-message cost `c`.

## Run

```bash
# uses the shared venv at the repo root; set it up there with: uv pip install -r requirements.txt
../.venv/bin/python main.py            # train gates, evaluate 20 seeds, write results/ (~3.5 min CPU)
../.venv/bin/python main.py --quick    # smoke test
../.venv/bin/python -m pytest -q
```

Individual stages:

```bash
python -m cacl.train_gate --mode counterfactual --episodes 60 --costs 0 0.5 1 2 4
python -m cacl.train_gate --mode td             --episodes 100 --costs 0 0.5 1 2 4
python -m cacl.run_experiments --seeds 20 --modes counterfactual td
python -m cacl.analysis
```

Outputs: `results/episodes.csv` (one row per episode), `results/summary.csv`
(IQM + bootstrap 95% CI via `rliable`), `results/*.png`.

## Watching the agents

```bash
./live.sh                          # same as: ../.venv/bin/python -m cacl.live (args pass through)
../.venv/bin/python -m cacl.live         # live: Python steps the sim and streams it to http://127.0.0.1:8000
../.venv/bin/python -m cacl.visualize    # offline: records episodes into results/replay.html
```

Both show two gates side by side on the same seed. In the live viewer you can switch
layout, gates and seed (each change restarts the episode), set play/pause/step and speed, and
scrub back through steps already played. The **learned (live c)** gate uses the gate trained
at c=0 and speaks when Q(speak) − Q(silent) > c, so dragging the cost slider shows the agents
talking more or less in real time. Stop the server with Ctrl+C. The live viewer needs
trained gates in `results/gates/` for the learned options; otherwise it offers
never/always/heuristic only.

The kitchens are drawn with three.js (r170, vendored in `cacl/static/` and inlined into both
pages, so they work offline). **3D / Top** switches between an isometric and a top-down camera.
When a chef messages its teammate, a speech bubble shows the announced task, and its announced
route stays on the floor as a dotted line ending in a pin. The route stays visible while the chef
keeps to it, which is the same rule the teammate uses to keep trusting the message.

## Code map

| File | Role |
|---|---|
| `cacl/kitchen.py` | static layout info: walkable cells, BFS distances, regions, corridors |
| `cacl/env_wrapper.py` | steps the overcooked-ai MDP; logs reward, blocked moves, messages |
| `cacl/planner.py` | space-time A* with a reservation table from the teammate's announced path |
| `cacl/tasks.py` | task definitions, validity, duplicate detection, scripted (fixed) task policy |
| `cacl/team.py` | sequential-communication loop, message memory, deadlock handling, cloning |
| `cacl/features.py` | decision context and the 17 gate features |
| `cacl/gates.py` | `Never`, `Always`, `Heuristic`, `Learned` (linear Q) gates |
| `cacl/counterfactual.py` | speak-vs-silent rollouts that produce training labels |
| `cacl/train_gate.py` | counterfactual Q-fitting and online TD Q-learning |
| `cacl/run_experiments.py`, `cacl/analysis.py` | evaluation grid, IQM/CI tables, plots |
| `cacl/visualize.py` | frame capture, page assembly (inlines `cacl/static/`); offline HTML replay |
| `cacl/live.py` | live viewer: local server, sim thread, server-sent event stream |
| `cacl/static/` | viewer page style (`viewer.css`), three.js board (`board.js`), vendored three.js |

See `docs/cacl_overview.html` for diagrams.

## Design decisions (worth stating in the report)

* **The task policy and executor are identical in every condition.** Communication changes
  only one input: the teammate's announced `{task, path}` or UNKNOWN. A message is used two
  ways. The task policy skips a task the teammate has claimed, and the A* planner reserves
  the teammate's path in space-time.
* **Messages are remembered.** The receiver keeps the teammate's task until it is observably
  finished. It keeps the path while the teammate's position matches it. This is why
  *selective* messaging can work at all.
* **Simplified SeqComm ordering.** Each step, the agent closer to finishing its task leads.
  The follower sees the leader's message the same step. The leader sees the follower's
  message one step later.
* **Deadlock handling (applies to all conditions).** After 3 stuck steps the agent detours
  around its teammate. After 5 it takes random steps. Without this, the no-communication
  baseline freezes head-on in Coordination Ring, which would make it a strawman.
* **Seed variation** comes from random start cells (within each agent's region) and 5%
  random actions. Random draws per step are fixed, so counterfactual branches share noise.
* **Counterfactual labels.** Clone the team, force speak or silent for one step, roll
  forward k=8 steps with silent gates, and compare:
  `benefit = Δ(sparse+shaped reward) + 1.0·Δblocked + 0.5·Δduplicate`.
  Labels don't depend on `c`, so one dataset trains every cost.
  Q targets: `speak → benefit − c`, `silent → 0`.

## Results (20 seeds/condition, horizon 400, IQM)

| Layout | never | always (800 msgs) | heuristic | learned-cf c=1 | learned-cf c=4 |
|---|---|---|---|---|---|
| Cramped Room: reward | 194 | 200 | 198 (177 msgs) | 200 (1 msg) | 194 (0 msgs) |
| Coordination Ring: reward | 158 | 222 | 220 (242 msgs) | 218 (153 msgs) | **220 (16 msgs)** |
| Coordination Ring: blocked moves | 135 | 7 | 8 | 6 | 10 |
| Forced Coordination: reward | 234 | 234 | 234 (0 msgs) | 234 (0 msgs) | 234 (0 msgs) |

Takeaways:

1. **Coordination Ring** is where communication matters (+64 reward). The learned gate keeps
   nearly all of that gain with **16 messages per episode, 2% of full communication**.
2. **Cramped Room:** communication removes most blocked moves (35→3) and duplicate-task steps
   (50→0), but reward barely moves. The single pot's 20-step cook time is the bottleneck.
   The learned gate correctly stops talking once `c ≥ 0.5`.
3. **Forced Coordination:** the agents are physically separated and their scripted jobs
   never overlap, so communication has no effect. The heuristic and counterfactual gates
   learn to stay silent. TD sends ~135 useless messages at low `c`.
4. **TD Q-learning is unstable and non-monotonic in `c`.** For example, in Coordination Ring
   c=2 sends fewer messages but scores worse than c=4. Sparse, delayed reward makes
   per-message credit assignment hard. The counterfactual labels fix this.

Caveats: the learned curve is noisy at intermediate costs (e.g. counterfactual c=0.5 in
Coordination Ring). Training seeds (10000+) never overlap evaluation seeds (0–19).

## Not done yet

* PPO task policy (the task policy is scripted).
* 2v2 eavesdropping stretch goal. This needs a custom N-agent grid, since overcooked-ai
  supports only 2 agents.

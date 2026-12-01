# Selective-Intent MARL: Handoff, Next Fixes & Next Steps

As of 2026-11-30 · Leo Ding

## Where things stand

The cooperative 2-agent study is complete on two layouts, Cramped Room and Coordination Ring. The open work is making the learned gate fit properly, adding the third layout the proposal promised, and turning the results into the write-up. Everything runs from `main` at commit `4fb019d`.

What exists today:

| Piece | File | Status |
| --- | --- | --- |
| Scripted controller (BFS routing, nearest-task choice), silent and always-send gates | `pilot.py` | Done. Pilot on seeds 0–23 |
| Heuristic conflict gate and its matched random baseline | `pilot.py`, `experiments.py` | Done. Results in `heuristic-results.json` |
| Learned gate: paired replay plus finite-horizon Q fit over 4 features | `learned.py` | Works, but the Q fit is biased and sparse (see Next fixes) |
| Cost sweep over 0, 0.10, 0.25, 0.50 with IQM and paired bootstrap intervals | `experiments.py`, `plots.py` | Done. Results in `learned-results.json` and `figures/cost-sweep.png` |
| Coordination counts (orders, blocked moves, duplicate commitments) per cost | `experiments.py` | Done, landed in the last commit |
| Unit tests | `test_learned.py` | Q targets, eligibility, budget matching, statistics |

Headline results on the 48 held-out seeds (2000–2047), IQM adjusted reward:

- **Coordination Ring:** the learned gate beats silence at every cost (about +7.6 to +8.3) while sending 4.5 to 6 messages per episode. It beats the heuristic only at cost 0.50.
- **Cramped Room:** no learned-gate interval excludes zero against silence or the matched random gate. By mean, silence leads the learned gate at every positive cost.
- **Heuristic:** its episodes are identical to always-send on every held-out seed, at about 10% of the messages (42.5 and 29.6 per episode).

The README has every table and the exact Q-update maths. Read it before touching `learned.py`.

## Next fixes

The learned gate's Q fit is the priority: it is biased and too sparse to trust, and that shows as poor results at cost 0. Every number below was measured on 2026-11-30 from the committed code. Do these in order, and regenerate the results JSON and README after fixes 1–4.

- [ ] **1. Unseen successors bootstrap as 0** (`learned.py:91`, `Outcome.target`)
    - Evidence: 3.0% of branch targets on Cramped Room and 6.4% on Coordination Ring read a `(t′, x′)` with no fitted value. Each adds 0 where the true reward-to-go is often 100 or more. In 1,081 and 1,435 probe-time pairs, only one branch has this, which skews that pair's send-vs-silent difference by the whole reward-to-go.
    - Change: back off to a coarser estimate, for example the same features in the nearest fitted band, or a per-`t` baseline from the mean silent-branch target. Or drop those pairs. The README documents the zero as a design choice, so update its Q-update section too.
    - Done when: the fit logs zero unseen bootstraps, and a unit test covers the fallback.
- [ ] **2. Too little training data per Q cell** (`learned.py:33–37`)
    - Evidence: 2,048 probes per layout fill 236 (band, features) cells on Cramped Room and 393 on Coordination Ring. The median cell holds 6 and 3 probes. 33% and 45% of cells hold 2 or fewer.
    - Change: raise `PROBES_PER_EPISODE` (or probe every eligible decision) and `TRAINING_SEEDS`. At 0.02 s per episode, 10× the data costs minutes. Widening `TIME_BIN_WIDTH` is the other lever.
    - Done when: fix 3's check passes.
- [ ] **3. Add a cost-0 sanity check for the learned gate** (`experiments.py`, `test_learned.py`)
    - Evidence: sending is free at cost 0, so the learned gate should do at least as well as the heuristic. On Coordination Ring it sends at only 22% of eligible conflicts (6.3 per episode against 29.2). It actively prefers silence at 25% of them, and its IQM reward is 3.33 below the heuristic (148.33 against 151.67).
    - Change: report learned minus heuristic at cost 0 as a named check, and flag it when the point estimate is below zero.
    - Done when: it passes on both layouts after fixes 1 and 2.
- [ ] **4. Too few evaluation and calibration seeds** (`experiments.py:38–43`)
    - Evidence: rewards move in 20-point steps (one soup). On Cramped Room, always-send minus silent is perfectly symmetric across the 48 held-out seeds (−40 × 2, −20 × 11, 0 × 22, +20 × 11, +40 × 2). The mean difference is exactly 0, and the +2.5 IQM difference is an artifact of the distribution's shape. Separately, the matched random gate drifts off budget on held-out seeds: 5.84 messages against the learned gate's 4.62 on Coordination Ring at cost 0.50, after matching at 5.54 on the 24 calibration seeds.
    - Change: grow `HELD_OUT_SEEDS` from 48 to about 500 and `CALIBRATION_SEEDS` from 24 to about 100. Keep the ranges disjoint.
    - Done when: held-out message budgets agree within 5%, and the README stops implying a reward effect on Cramped Room.
- [ ] **5. Name a primary comparison**
    - Evidence: the README reports about 100 unadjusted 95% intervals, so a few will exclude zero by chance.
    - Change: declare learned minus matched random gate as the primary test and label the rest exploratory, or apply a Holm correction.
- [ ] **6. Housekeeping**
    - Add a `.gitignore` for `__pycache__/`, which is currently untracked.
    - The README gives heuristic message counts as a mean in one sentence (44.8 and 29.2) and as an IQM in another (42.5 and 29.6). Label which statistic each one is.

## Next steps

After the fixes, the most useful experiment is a layout where sending hurts. That is where a learned gate can beat both baselines, and two such layouts already run with the current controller.

On two layouts not yet in the sweep, sharing intentions costs 20 to 34 reward. Heuristic gate minus silent, team reward per 400-tick episode, 48 held-out seeds (2000–2047), paired mean with bootstrap 95% interval. Run on 2026-11-30 from commit `4fb019d` with no code changes:

| Layout | In current sweep | Heuristic − silent | 95% interval |
| --- | --- | ---: | ---: |
| Coordination Ring | Yes | +11.25 | +3.75 to +18.75 |
| Cramped Room | Yes | 0.00 | −5.00 to +5.00 |
| Counter Circuit | No | −1.67 | −9.17 to +5.83 |
| Asymmetric Advantages | No | −20.00 | −20.00 to −20.00 |
| Cramped Corridor | No | −34.12 | −55.12 to −14.44 |

On Asymmetric Advantages, every one of the 48 seeds loses exactly one soup. On the 24 seeds checked, the heuristic and always-send earned the same reward on all three new layouts, so the loss comes from the give-way rule, not from the gate.

1. **Sweep Asymmetric Advantages and Cramped Corridor.** Add them through a new tuple in `experiments.py`, not `pilot.LAYOUTS`, which would change `pilot-results.json`. First pull a trace with `capture_trace=True` to see why yielding costs a soup.
    - Team decision: keep the give-way rule in `Controller.decide` (`pilot.py:173–184`) as it is, or fix it. Keeping it is the stronger study, because learning when to stay silent is the gate's job. Fixing it changes every existing result.
2. **Settle Forced Coordination.** The proposal names it, but every condition scores 0 there. The controller has no task for passing items over a counter. Either add place and pick-up counter tasks to `Controller.candidates` (`pilot.py:115`), or drop it from the write-up and use the layouts above.
3. **Add the gate features the proposal promised.** Today the gate sees the sender's task, steps capped at 4, lead capped at 3 and time left. The proposal also lists teammate distance and projected path crossings.
4. **Make messages address blocked moves.** Coordination Ring has 184–193 blocked moves per episode, and the heuristic does not reduce them (+8.08, interval −10.29 to +25.29). A receiver that routes around the sender's announced path would test the proposal's physical-obstruction claim.
5. **Finish the figures.** `plots.py` only draws adjusted reward. Add a coordination figure (blocked moves and duplicate commitments by condition) and messages per episode.
6. **Write the report.** Every metric the proposal promised exists except the third layout. Open question: the report deadline and format.

The proposal's optional PPO task policy can stay out. The scripted controller already holds task choice fixed across conditions, which is what the comparison needs.

## How to run

Everything is seeded and runs on a laptop CPU. On 2026-11-30, all three scripts reproduced the committed JSON byte for byte: the pilot in 2 s, the heuristic experiment in 10 s and the learned sweep in 4 min 47 s.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt        # pins overcooked-ai to commit 739950a
.venv/bin/python -m unittest              # 9 tests, under 1 s
.venv/bin/python pilot.py --output /tmp/pilot.json
.venv/bin/python experiments.py heuristic --output /tmp/heuristic.json
.venv/bin/python experiments.py learned --output /tmp/learned.json [--costs 0 0.1 0.25 0.5]
.venv/bin/python plots.py --results learned-results.json --output figures/cost-sweep.png
```

After any change, `cmp` each new JSON against the committed one. If they differ, the change moved results and the README tables need regenerating in the same commit.

Seed ranges must stay disjoint. Never evaluate on a range you tuned on.

| Use | Seeds | Where set |
| --- | --- | --- |
| Pilot and heuristic experiment | 0–23 | `pilot.SCENARIOS` |
| Random-gate calibration | 100–123 | `experiments.CALIBRATION_SEEDS` |
| Learned-gate training | 1000–1511 | `learned.TRAINING_SEEDS` |
| Held-out evaluation | 2000–2047 | `experiments.HELD_OUT_SEEDS` |

Working conventions from the commit history: one change per commit, results JSON and README regenerated together, and a unit test for any new statistic or Q-target logic.

## Out of scope: 2v2 adversarial

Leo owns the 2v2 adversarial extension, the proposal's stretch goal where an opposing team overhears broadcast intentions. Leave it out of this list of work.

It is likely to build on the same episode loop, so check with Leo before changing any of these shared interfaces in `pilot.py`:

- the `SendPolicy` signature `(controller, state, sender, intent) -> bool`
- `Controller.decide` and its `message` and `back_off` arguments
- `run_episode` and the `Metrics` fields

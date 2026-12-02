# Selective intention communication in Overcooked-AI

Can two agents coordinate better if one tells the other what it plans to do?
In this pilot, sharing an intention every tick increased average team reward
by 2.9% on Cramped Room and 10.8% on Coordination Ring. The agents also got in
each other's way less often on both maps.

## What we built

[`pilot.py`](pilot.py) runs two scripted agents in Overcooked-AI. The agents
choose tasks with rules and use shortest-path search to reach the relevant
kitchen tile. The same controller runs in both conditions.

Each tick, one agent picks a task and target tile first. In the **silent**
condition it keeps that choice private. In **always-send** it tells its partner
what it plans to do, or sends an idle message if it has no task. If both want
the same exclusive target and the sender has a clear route and can get there
at least as quickly, the receiver picks another task or waits. The message
expires after that decision. Overcooked-AI applies both actions together, and
the agents swap sender and receiver roles on the next tick.

We ran 24 pairs of 400-tick episodes on each map. Within each pair, both
conditions used the same seed for starting orientations, route tie-breaking,
the first sender, and collision recovery choices.

## What happened

Values are averages per episode. Team reward is the simulator's raw reward,
and orders are completed soup deliveries. A blocked move is an attempted move
onto a floor tile that the simulator cancels because of a player collision.
We count a duplicate commitment when both agents choose the same exclusive
target on the same tick, such as the final ingredient slot in a pot.

| Layout | Condition | Team reward | Orders | Messages | Blocked moves | Duplicate commitments |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | Silent | 199.17 | 9.96 | 0 | 80.04 | 47.33 |
| Cramped Room | Always-send | 205.00 | 10.25 | 400 | 68.38 | 31.33 |
| Coordination Ring | Silent | 139.17 | 6.96 | 0 | 197.75 | 25.33 |
| Coordination Ring | Always-send | 154.17 | 7.71 | 400 | 185.63 | 12.04 |

On Cramped Room, always-send earned more reward in 7 pairs, tied in 15, and
earned less in 2. On Coordination Ring, the counts were 12, 9, and 3.
The [saved traces](pilot-results.json) show decisions from the same state
with and without a message. On Cramped Room, the receiver waits after
learning that its partner is heading to start the soup. On Coordination Ring,
the receiver turns toward a different onion dispenser.

## Conflict-based sending

After choosing its task, the sender checks if the teammate could use the same
exclusive target given the visible kitchen state and what the teammate holds.
For example, two agents carrying onions can compete for the last slot in a
pot. The sender sends only if it has a route around the teammate and can reach
the target at least as quickly. The receiver chooses its intention and action
after this decision.

We evaluated the rule on the original 24 paired seeds per layout. The random
policy makes an independent send decision each tick. We calibrated its rate
on seeds 100–123 per layout and averaged eight random runs per evaluation seed.
Values are interquartile means (IQMs) over seeds. The gain is the rule's IQM
minus the random policy's IQM, with a paired bootstrap 95% interval (see
[Statistics](#statistics)).

| Layout | Rule reward | Rule messages | Random reward | Random messages | Paired reward gain (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 208.33 | 39.50 | 201.88 | 46.85 | +6.46 (−1.25 to +13.75) |
| Coordination Ring | 151.67 | 30.00 | 139.38 | 26.98 | +12.29 (+1.67 to +25.00) |

The rule matched always-send reward on every paired seed. On average it used
89.1% fewer messages on Cramped Room and 92.4% fewer on Coordination Ring. The
interval for Cramped Room includes zero. The interval for Coordination Ring
favors the rule. The mean-based comparison agrees: +4.48 (−0.21 to +9.69) and
+14.90 (+5.10 to +25.31). See [heuristic-results.json](heuristic-results.json)
for per-seed metrics, both statistics and the calibration rates.

## Learned sending

The learned policy uses the same send decision as the other policies. At a
potential conflict, its inputs are the sender's task, its distance to the
target, how many steps sooner it can get there than the teammate, and the
number of ticks left in the episode. The gate stays silent on the final tick,
when an eligible message cannot change team reward.

### Q update

The policy is fit with undiscounted, finite-horizon Q-learning over the send
gate's decisions ([`learned.py`](learned.py)). A decision is one eligible
conflict, described by features `x = (task, sender steps, lead)`, where
sender steps is capped at 4 and lead at 3. The time left in the episode is
`t = HORIZON − tick`. The two actions are `a ∈ {silent, send}`.

**Paired transitions.** Each training episode runs with random sending at an
exploration rate of 0, 0.5 or 1 per eligible conflict, cycling across seeds.
At up to four sampled conflicts, we rerun the episode with the opposite
choice at that tick only. Both runs use the same simulator seed and the same
gate random stream, so they stay identical before the decision. For each
branch we record:

- `r_k`: team reward `k` ticks after the decision, up to the next eligible
  conflict or the end of the episode.
- `Δ`: ticks until that next conflict.
- `x′`: the features at that conflict, or none if the episode ended first.

**Target.** For a branch observed from a decision with `t` ticks left:

```
y(t) = Σ_{k < min(Δ, t)} r_k  +  max_a′ Q(t − Δ, x′, a′)
```

The bootstrap term is zero when there is no `x′` or when `t − Δ ≤ 1`,
because the gate stays silent on the final tick. An unseen `(t, x′)` also
counts as zero. The max makes the update off-policy. Only rewards up to the
next conflict come from the exploration policy. Later rewards come from the
greedy fitted values.

**Update.** With `c` as the cost per message, and averaging over the
transitions `P(t, x)` pooled for that state:

```
Q(t, x, silent) = mean_{p ∈ P(t, x)} y_silent(t)
Q(t, x, send)   = mean_{p ∈ P(t, x)} y_send(t)  −  c
```

The cost is charged once, on the send branch, for the current message. No
message can be sent between eligible conflicts. Later messages pay their cost
through the bootstrapped `Q(·, send)` values.

**Fitting order and pooling.** `t` runs from 2 up to `HORIZON`. Every
bootstrap reads a strictly smaller `t − Δ`, so the targets are already
final when they are used. This makes one backward-induction sweep, not
an iterative fit. Data is sparse at each exact tick, so `P(t, x)` pools all
transitions with the same features whose recorded time left falls in the
same 25-tick band as `t`. Each one is then re-targeted with the exact `t`.
Rewards past `t` are dropped, and the bootstrap is read at `t − Δ`. A
transition recorded with fewer than `t` ticks left is used only if both
branches reached a next conflict. Otherwise the episode end would have cut
off rewards that a longer horizon would have counted.

**Acting.** The gate sends when `Q(t, x, send) > Q(t, x, silent)`. It stays
silent on ties, on unseen states, on ineligible ticks and on the final tick.
The same paired transitions are refit for each message cost, which gives one
policy per cost.

We trained separately on each layout using 512 seeds (1000–1511), with up
to four paired decisions sampled per seed. We evaluated all costs and
baselines on the same 48 held-out seeds (2000–2047) per layout. The random
baseline for the learned gate uses the same eligible conflict opportunities.
We calibrated its per-opportunity probability on seeds 100–123 to approximate
the learned gate's mean message count at each cost.

## Cost sweep

All four conditions are scored on the same 48 held-out seeds at each message
cost. Adjusted reward is team reward minus the cost times messages sent, per
episode. Silent, always-send and the heuristic do not change with cost, so only
their adjusted reward moves. The learned gate is refit for each cost.

![IQM adjusted reward against message cost for each condition](figures/cost-sweep.png)

Shaded bands are bootstrap 95% intervals for each condition's IQM.
Always-send pays for 400 messages per episode and leaves the plotted range
by a cost of 0.10.

| Layout | Cost | Silent | Always send | Heuristic | Learned | Learned messages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | 205.83 | 208.33 | 208.33 | 209.17 | 12.29 |
| Cramped Room | 0.10 | 205.83 | 168.33 | 203.98 | 206.22 | 12.29 |
| Cramped Room | 0.25 | 205.83 | 108.33 | 197.45 | 204.71 | 10.25 |
| Cramped Room | 0.50 | 205.83 | 8.33 | 186.56 | 202.88 | 8.17 |
| Coordination Ring | 0.00 | 140.00 | 151.67 | 151.67 | 148.33 | 6.08 |
| Coordination Ring | 0.10 | 140.00 | 111.67 | 148.57 | 147.66 | 5.92 |
| Coordination Ring | 0.25 | 140.00 | 51.67 | 143.94 | 147.71 | 5.33 |
| Coordination Ring | 0.50 | 140.00 | −48.33 | 136.21 | 147.60 | 4.54 |

Values are IQM adjusted reward, and the last column is the learned gate's IQM
messages per episode. The heuristic sends a mean of 44.8 messages on Cramped
Room and 29.2 on Coordination Ring at every cost.

Paired differences in IQM adjusted reward, with bootstrap 95% intervals:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random | Heuristic − silent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | +3.33 (−5.83 to +10.00) | +0.83 (−5.83 to +8.33) | +0.94 (−6.04 to +5.21) | +2.50 (−6.67 to +9.17) |
| Cramped Room | 0.10 | +0.39 (−7.80 to +6.80) | +2.25 (−4.45 to +10.55) | −0.71 (−7.76 to +4.18) | −1.85 (−12.15 to +5.67) |
| Cramped Room | 0.25 | −1.12 (−10.68 to +5.45) | +7.26 (−0.09 to +15.39) | −0.02 (−8.96 to +6.01) | −8.39 (−19.55 to +0.02) |
| Cramped Room | 0.50 | −2.96 (−12.65 to +3.92) | +16.31 (+8.08 to +25.71) | +0.66 (−8.60 to +7.38) | −19.27 (−32.19 to −8.96) |
| Coordination Ring | 0.00 | +8.33 (+2.50 to +15.00) | −3.33 (−10.83 to +4.17) | +4.69 (−1.25 to +10.00) | +11.67 (+5.00 to +18.33) |
| Coordination Ring | 0.10 | +7.66 (+1.79 to +14.34) | −0.92 (−8.48 to +6.58) | +5.02 (−0.93 to +10.47) | +8.57 (+2.22 to +15.06) |
| Coordination Ring | 0.25 | +7.71 (+1.79 to +14.39) | +3.77 (−3.83 to +11.46) | +7.67 (+1.64 to +13.21) | +3.94 (−2.02 to +10.16) |
| Coordination Ring | 0.50 | +7.60 (+2.06 to +14.00) | +11.40 (+3.83 to +18.77) | +8.95 (+3.29 to +14.33) | −3.79 (−9.60 to +2.02) |

"Random" is the random gate with the learned gate's eligibility rules,
calibrated to its message budget at each cost.

On Coordination Ring, the learned gate beat silence at every cost. It beat the
matched random gate at 0.25 and 0.50, and the heuristic at 0.50. The
heuristic's advantage over silence shrinks as cost rises, because it sends
about 29 messages per episode to the learned gate's 5 or 6. On Cramped Room, no learned-gate interval excludes
zero against silence or random. The learned gate beat the heuristic at 0.50,
and the heuristic fell below silence there. By mean adjusted reward, silence
led the learned gate by 2.02, 4.32 and 6.09 points at the three positive costs
on Cramped Room. The IQM drops the top and bottom quarter of episodes, so the
two statistics can disagree in size. See
[learned-results.json](learned-results.json) for every pairwise comparison,
both statistics and per-seed metrics.

### Coordination

The sweep also records completed orders, blocked moves and duplicate
commitments per episode, as defined in [What happened](#what-happened). Each
delivered soup is worth 20 reward, so orders are team reward divided by 20
and follow the reward results above. The message cost does not enter these
counts. Only the learned gate and its matched random gate change across
costs, because they are refit or recalibrated at each one.

The heuristic's episodes matched always-send's on all 48 held-out seeds,
apart from the message count. It sends whenever a message could change the
receiver's choice, and no other message changes behavior.

| Layout | Condition | Messages | Orders | Blocked moves | Duplicate commitments |
| --- | --- | ---: | ---: | ---: | ---: |
| Cramped Room | Silent | 0 | 10.29 | 78.33 | 34.54 |
| Cramped Room | Always send | 400 | 10.42 | 67.42 | 30.46 |
| Cramped Room | Heuristic | 42.50 | 10.42 | 67.42 | 30.46 |
| Cramped Room | Learned, cost 0.00 | 12.29 | 10.46 | 71.75 | 33.42 |
| Cramped Room | Learned, cost 0.10 | 12.29 | 10.38 | 72.71 | 36.88 |
| Cramped Room | Learned, cost 0.25 | 10.25 | 10.38 | 74.17 | 40.58 |
| Cramped Room | Learned, cost 0.50 | 8.17 | 10.38 | 75.12 | 40.54 |
| Coordination Ring | Silent | 0 | 7.00 | 184.46 | 23.54 |
| Coordination Ring | Always send | 400 | 7.58 | 192.54 | 11.29 |
| Coordination Ring | Heuristic | 29.58 | 7.58 | 192.54 | 11.29 |
| Coordination Ring | Learned, cost 0.00 | 6.08 | 7.42 | 191.04 | 20.54 |
| Coordination Ring | Learned, cost 0.10 | 5.92 | 7.42 | 191.08 | 20.54 |
| Coordination Ring | Learned, cost 0.25 | 5.33 | 7.46 | 188.00 | 20.79 |
| Coordination Ring | Learned, cost 0.50 | 4.54 | 7.50 | 188.62 | 20.96 |

Values are IQMs per episode. Paired differences in IQM, with bootstrap 95%
intervals, follow. Negative values mean fewer events. The heuristic's
differences from silence are the same at every cost:

| Layout | Heuristic − silent: blocked moves | Heuristic − silent: duplicate commitments |
| --- | ---: | ---: |
| Cramped Room | −10.92 (−13.92 to −7.79) | −4.08 (−18.50 to +9.17) |
| Coordination Ring | +8.08 (−10.29 to +25.29) | −12.25 (−14.46 to −10.04) |

Blocked moves:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | −6.58 (−9.75 to −3.17) | +4.33 (+0.62 to +8.08) | −2.71 (−5.18 to +0.11) |
| Cramped Room | 0.10 | −5.62 (−8.75 to −2.29) | +5.29 (+1.50 to +9.04) | −2.18 (−4.44 to +0.24) |
| Cramped Room | 0.25 | −4.17 (−7.12 to −1.17) | +6.75 (+3.33 to +9.96) | −1.52 (−3.54 to +0.49) |
| Cramped Room | 0.50 | −3.21 (−6.12 to −0.33) | +7.71 (+4.29 to +10.83) | −0.89 (−3.13 to +1.36) |
| Coordination Ring | 0.00 | +6.58 (−8.67 to +22.17) | −1.50 (−15.00 to +13.54) | −0.27 (−12.47 to +13.41) |
| Coordination Ring | 0.10 | +6.62 (−8.62 to +22.17) | −1.46 (−14.96 to +13.54) | +0.65 (−11.59 to +14.35) |
| Coordination Ring | 0.25 | +3.54 (−11.75 to +19.17) | −4.54 (−18.38 to +10.25) | −2.55 (−15.47 to +11.92) |
| Coordination Ring | 0.50 | +4.17 (−11.50 to +20.83) | −3.92 (−17.21 to +11.25) | −1.99 (−15.09 to +13.24) |

Duplicate commitments:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | −1.12 (−12.83 to +10.92) | +2.96 (−7.38 to +12.96) | +0.61 (−8.18 to +10.16) |
| Cramped Room | 0.10 | +2.33 (−9.54 to +14.33) | +6.42 (−5.04 to +17.13) | +4.12 (−5.67 to +13.80) |
| Cramped Room | 0.25 | +6.04 (−5.42 to +17.08) | +10.13 (−1.50 to +20.83) | +8.48 (−1.67 to +19.12) |
| Cramped Room | 0.50 | +6.00 (−5.58 to +17.29) | +10.08 (−1.38 to +20.92) | +7.82 (−2.25 to +18.64) |
| Coordination Ring | 0.00 | −3.00 (−5.75 to −0.42) | +9.25 (+7.00 to +11.46) | +0.03 (−2.43 to +2.49) |
| Coordination Ring | 0.10 | −3.00 (−5.75 to −0.42) | +9.25 (+7.00 to +11.46) | −0.12 (−2.65 to +2.38) |
| Coordination Ring | 0.25 | −2.75 (−5.50 to −0.21) | +9.50 (+7.21 to +11.71) | −0.26 (−2.70 to +2.15) |
| Coordination Ring | 0.50 | −2.58 (−5.25 to −0.08) | +9.67 (+7.71 to +11.54) | −0.39 (−2.86 to +1.92) |

Messages fixed a different problem on each map. On Cramped Room, the
heuristic cut blocked moves, and its interval for duplicate commitments
includes zero. On Coordination Ring, it cut duplicate commitments, and its
interval for blocked moves includes zero. Unlike the pilot seeds, these
held-out seeds show no clear drop in blocked moves on Coordination Ring.

The learned gate moved the same count as the heuristic on each map, by less.
At every cost it had fewer blocked moves than silence on Cramped Room and
fewer duplicate commitments on Coordination Ring, though the upper ends of
the Coordination Ring intervals are close to zero. In both cases the
heuristic removed more. The learned gate also sent far fewer messages: 4.5 to
12.3 per episode, against the heuristic's 42.5 and 29.6. No interval for
the learned gate against its matched random gate excludes zero on either
count. So these counts do not show where its reward gain over random on
Coordination Ring comes from. The `coordination` entry of each cost-sweep row
in [learned-results.json](learned-results.json) holds both statistics and
every pairwise comparison, including the random gates.

## Statistics

Each condition is summarized by its interquartile mean (IQM) over evaluation
seeds: the mean after dropping the lowest and highest quarter of episodes,
as in `scipy.stats.trim_mean(x, 0.25)`. IQM is less sensitive to a few
unusual episodes than the mean and less noisy than the median. A
condition's interval is a 2000-sample percentile bootstrap over seeds. A
comparison between two conditions reports the difference of their IQMs. Each
bootstrap sample draws seeds with replacement and uses the same seeds for
both conditions, so the interval keeps the seed pairing. The results files
also keep the mean and the bootstrap interval of the per-seed mean
difference. Random baselines average eight runs per seed before the
summary.

## Watch the agents

```sh
.venv/bin/python viewer.py
```

This opens a page at http://127.0.0.1:8000 that plays two send policies side
by side on the same seed: silent, always-send, the heuristic, the learned gate
or random sending. Each panel shows the chefs, each one's private target, the
sender's announced target and running totals for reward, adjusted reward,
messages, blocked moves and duplicate commitments. You can change the layout,
seed, message cost and random send rate, and play, step or scrub through the
400 ticks. The learned gate is refit whenever the message cost changes.

The first time a layout uses the learned gate, the server collects that
layout's training replays, which takes about 30 seconds. They are cached in
`.viewer-cache/`. Starting settings can be put in the URL, for example
`?layout=cramped_room&seed=2000&left=heuristic&right=learned&cost=0.5&tick=120`.

## Code

| File | What it does |
| --- | --- |
| [`pilot.py`](pilot.py) | Scripted controller, the silent, always-send and heuristic gates, and the episode loop. Runs the silent vs always-send pilot. |
| [`learned.py`](learned.py) | Paired replay and the finite-horizon Q fit for the learned gate. |
| [`experiments.py`](experiments.py) | Random baselines and their calibration, IQM and bootstrap statistics, and the heuristic and cost-sweep experiments. |
| [`plots.py`](plots.py) | Draws the cost-sweep figure from `learned-results.json`. |
| [`test_learned.py`](test_learned.py) | Unit tests for the Q targets, the eligibility rules, budget matching and the statistics. |
| [`viewer.py`](viewer.py) | Local web page that plays two send policies side by side, with tunable cost and seed. |
| [`test_viewer.py`](test_viewer.py) | Tests that the viewer's per-tick frames match the episode metrics. |

## Run it locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The simulator revision is
pinned in [`requirements.txt`](requirements.txt).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -m unittest
.venv/bin/python pilot.py --output /tmp/overcooked-pilot.json
cmp pilot-results.json /tmp/overcooked-pilot.json
.venv/bin/python experiments.py heuristic --output /tmp/overcooked-heuristic.json
cmp heuristic-results.json /tmp/overcooked-heuristic.json
.venv/bin/python experiments.py learned --output /tmp/overcooked-learned.json
cmp learned-results.json /tmp/overcooked-learned.json
.venv/bin/python plots.py --results learned-results.json --output figures/cost-sweep.png
```

[`pilot-results.json`](pilot-results.json) contains both conditions' metrics
for each seed and one controlled trace per map.

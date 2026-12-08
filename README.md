# Selective intention communication in Overcooked-AI

Can two agents coordinate better if one tells the other what it plans to do?
In this pilot, sharing an intention every tick increased average team reward
by 2.9% on Cramped Room and 10.8% on Coordination Ring. The agents also got in
each other's way less often on both maps. On Forced Coordination, where the
agents work in separate halves of the kitchen and hand items across a counter,
communication made no difference (see [Forced Coordination](#forced-coordination)).
On Asymmetric Advantages and Cramped Corridor, sending lowered reward, and
the learned gate learned to stay almost silent (see
[Layouts where sending lowers reward](#layouts-where-sending-lowers-reward)).

## What we built

[`pilot.py`](pilot.py) runs two scripted agents in Overcooked-AI. The agents
choose tasks with rules and use shortest-path search to reach the relevant
kitchen tile. The same controller runs in both conditions.

When an agent cannot reach any useful target itself, it falls back to counter
handoffs: it drops an onion or dish on an empty counter its teammate can
reach, or picks one up from a counter if it can use it. An agent fetches items
for its teammate only until the counters and hands hold what the pots need.
These tasks are used only when no direct task is reachable, even without a
message, so they never trigger on Cramped Room or Coordination Ring, and the
results for those two layouts are unchanged by them.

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
on seeds 100–199 per layout and averaged eight random runs per evaluation seed.
Values are interquartile means (IQMs) over seeds. The gain is the rule's IQM
minus the random policy's IQM, with a paired bootstrap 95% interval (see
[Statistics](#statistics)).

| Layout | Rule reward | Rule messages | Random reward | Random messages | Paired reward gain (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 208.33 | 39.50 | 201.88 | 42.90 | +6.46 (−1.25 to +13.75) |
| Coordination Ring | 151.67 | 30.00 | 139.38 | 26.78 | +12.29 (+1.67 to +25.00) |
| Forced Coordination | 280.00 | 0.00 | 280.00 | 0.00 | 0.00 (0.00 to 0.00) |
| Asymmetric Advantages | 160.00 | 124.50 | 180.00 | 123.66 | −20.00 (−20.00 to −19.58) |
| Cramped Corridor | 147.00 | 23.92 | 187.03 | 28.62 | −40.03 (−72.19 to −13.78) |

The rule matched always-send reward on every paired seed. On average it used
89.1% fewer messages on Cramped Room and 92.4% fewer on Coordination Ring. The
interval for Cramped Room includes zero. The interval for Coordination Ring
favors the rule. The mean-based comparison agrees: +4.48 (−0.31 to +9.69) and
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
because the gate stays silent on the final tick. When no probe fitted
`(t − Δ, x′)`, the bootstrap uses a baseline `B(t − Δ)` instead: the mean
silent-branch target over every probe fitted at that time, whatever its
features. An unseen successor's true reward-to-go is often 100 or more, so
counting it as zero, as an earlier version did, skewed one branch of a pair
by that much. Every bootstrap in the committed results reads either a
fitted value or a baseline. The max makes the update off-policy. Only rewards up to the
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
bootstrap reads a strictly smaller `t − Δ`, so the targets and baselines
are already final when they are used. This makes one backward-induction sweep, not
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

We trained separately on each layout using 1,000 seeds (1000–1999), with up
to 20 paired decisions sampled per seed, about 20,000 per layout. We
evaluated all costs and baselines on the same 500 held-out seeds (2000–2499)
per layout. The random baseline for the learned gate uses the same eligible
conflict opportunities. We calibrated its per-opportunity probability on
seeds 100–199 to approximate the learned gate's mean message count at each
cost.

## Cost sweep

All four conditions are scored on the same 500 held-out seeds at each message
cost. Adjusted reward is team reward minus the cost times messages sent, per
episode. Silent, always-send and the heuristic do not change with cost, so only
their adjusted reward moves. The learned gate is refit for each cost.

![IQM adjusted reward against message cost for each condition](figures/cost-sweep.png)

Shaded bands are bootstrap 95% intervals for each condition's IQM.
Always-send pays for 400 messages per episode and leaves the plotted range
by a cost of 0.10.

| Layout | Cost | Silent | Always send | Heuristic | Learned | Learned messages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | 204.56 | 209.68 | 209.68 | 209.44 | 15.57 |
| Cramped Room | 0.10 | 204.56 | 169.68 | 205.85 | 208.49 | 13.36 |
| Cramped Room | 0.25 | 204.56 | 109.68 | 200.10 | 206.91 | 10.44 |
| Cramped Room | 0.50 | 204.56 | 9.68 | 190.51 | 206.05 | 3.55 |
| Coordination Ring | 0.00 | 141.92 | 150.80 | 150.80 | 148.08 | 9.94 |
| Coordination Ring | 0.10 | 141.92 | 110.80 | 147.93 | 146.88 | 7.77 |
| Coordination Ring | 0.25 | 141.92 | 50.80 | 143.62 | 146.21 | 6.46 |
| Coordination Ring | 0.50 | 141.92 | −49.20 | 136.44 | 144.81 | 4.78 |
| Forced Coordination | 0.00 | 280.00 | 280.00 | 280.00 | 280.00 | 0.00 |
| Forced Coordination | 0.10 | 280.00 | 240.00 | 280.00 | 280.00 | 0.00 |
| Forced Coordination | 0.25 | 280.00 | 180.00 | 280.00 | 280.00 | 0.00 |
| Forced Coordination | 0.50 | 280.00 | 80.00 | 280.00 | 280.00 | 0.00 |
| Asymmetric Advantages | 0.00 | 180.00 | 160.00 | 160.00 | 180.00 | 3.00 |
| Asymmetric Advantages | 0.10 | 180.00 | 120.00 | 147.55 | 179.70 | 3.00 |
| Asymmetric Advantages | 0.25 | 180.00 | 60.00 | 128.88 | 179.25 | 3.00 |
| Asymmetric Advantages | 0.50 | 180.00 | −40.00 | 97.75 | 178.50 | 3.00 |
| Cramped Corridor | 0.00 | 189.00 | 172.62 | 172.62 | 187.74 | 4.51 |
| Cramped Corridor | 0.10 | 189.00 | 132.62 | 169.96 | 187.19 | 4.00 |
| Cramped Corridor | 0.25 | 189.00 | 72.62 | 165.97 | 185.77 | 3.68 |
| Cramped Corridor | 0.50 | 189.00 | −27.38 | 159.32 | 184.05 | 3.28 |

Values are IQM adjusted reward, and the last column is the learned gate's IQM
messages per episode. At every cost the heuristic sends a mean of 42.08
messages per episode on Cramped Room and 27.89 on Coordination Ring (IQMs
38.49 and 27.84).

Paired differences in IQM adjusted reward, with bootstrap 95% intervals:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random | Heuristic − silent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | +4.88 (+2.64 to +7.04) | −0.24 (−0.96 to +0.48) | +2.09 (+0.49 to +3.62) | +5.12 (+2.88 to +7.28) |
| Cramped Room | 0.10 | +3.93 (+1.73 to +6.09) | +2.64 (+1.03 to +4.25) | +2.93 (+1.20 to +4.53) | +1.29 (−1.13 to +3.59) |
| Cramped Room | 0.25 | +2.35 (+0.15 to +4.53) | +6.81 (+4.60 to +8.89) | +3.56 (+1.82 to +5.30) | −4.46 (−7.11 to −1.91) |
| Cramped Room | 0.50 | +1.49 (−0.51 to +3.34) | +15.54 (+12.62 to +18.40) | +2.92 (+1.19 to +4.53) | −14.05 (−17.17 to −11.05) |
| Coordination Ring | 0.00 | +6.16 (+3.44 to +9.12) | −2.72 (−4.40 to −1.04) | +3.33 (+1.52 to +5.11) | +8.88 (+6.00 to +11.92) |
| Coordination Ring | 0.10 | +4.96 (+2.16 to +7.98) | −1.05 (−2.84 to +0.79) | +3.72 (+1.90 to +5.56) | +6.01 (+3.08 to +9.00) |
| Coordination Ring | 0.25 | +4.29 (+1.54 to +7.42) | +2.59 (+0.69 to +4.41) | +4.81 (+2.94 to +6.63) | +1.70 (−1.22 to +4.70) |
| Coordination Ring | 0.50 | +2.89 (+0.25 to +5.80) | +8.36 (+6.37 to +10.40) | +4.69 (+2.85 to +6.56) | −5.48 (−8.35 to −2.44) |
| Asymmetric Advantages | 0.00 | +0.00 (+0.00 to +0.00) | +20.00 (+20.00 to +20.00) | +0.00 (+0.00 to +0.00) | −20.00 (−20.00 to −20.00) |
| Asymmetric Advantages | 0.10 | −0.30 (−0.30 to −0.30) | +32.15 (+32.09 to +32.21) | +0.03 (+0.03 to +0.04) | −32.45 (−32.51 to −32.39) |
| Asymmetric Advantages | 0.25 | −0.75 (−0.75 to −0.75) | +50.38 (+50.24 to +50.53) | +0.08 (+0.07 to +0.10) | −51.12 (−51.28 to −50.99) |
| Asymmetric Advantages | 0.50 | −1.50 (−1.50 to −1.50) | +80.75 (+80.47 to +81.06) | +0.17 (+0.14 to +0.20) | −82.25 (−82.56 to −81.97) |
| Cramped Corridor | 0.00 | −1.26 (−4.54 to +1.01) | +15.12 (+8.32 to +20.16) | +6.99 (+3.18 to +9.10) | −16.38 (−20.92 to −10.08) |
| Cramped Corridor | 0.10 | −1.81 (−5.07 to +0.69) | +17.23 (+10.66 to +22.36) | +6.99 (+3.29 to +9.13) | −19.04 (−23.58 to −12.70) |
| Cramped Corridor | 0.25 | −3.23 (−6.46 to −0.85) | +19.80 (+13.05 to +25.36) | +5.00 (+1.41 to +7.45) | −23.03 (−27.58 to −16.66) |
| Cramped Corridor | 0.50 | −4.95 (−8.09 to −1.89) | +24.74 (+18.01 to +30.39) | +2.76 (−0.86 to +5.42) | −29.68 (−34.23 to −23.31) |

"Random" is the random gate with the learned gate's eligibility rules,
calibrated to its message budget at each cost.
On Forced Coordination every one of these differences is exactly 0.00
(0.00 to 0.00) at every cost, so those rows are left out.

On both original layouts, the learned gate beat its matched random gate at
every cost: by +2.09 to +3.56 on Cramped Room and +3.33 to +4.81 on
Coordination Ring. It sends about as many messages as that gate, so it picks
better conflicts to message, not just fewer. It beat silence at every cost
on Coordination Ring and at every cost but 0.50 on Cramped Room. Against the
heuristic, it trailed at cost 0 on Coordination Ring (see
[Checks](#checks)), was within noise at cost 0 on Cramped Room and at 0.10 on
Coordination Ring, and led everywhere else as the heuristic's messages grew
expensive. The heuristic beat silence at cost 0 on both layouts (+5.12 and
+8.88), and fell below it from cost 0.25 on Cramped Room and at 0.50 on
Coordination Ring.

By mean adjusted reward, learned minus silent on Cramped Room is +2.76,
+1.44, −0.81 and −0.04 at the four costs, and the last two intervals include
zero. The IQM drops the top and bottom quarter of episodes, so the two
statistics can disagree. The gain over the matched random gate holds under
both. See [learned-results.json](learned-results.json) for every pairwise
comparison, both statistics and per-seed metrics.

### Checks

Each layout's entry in [learned-results.json](learned-results.json) has a
`checks` entry, and the experiment prints any that fail.

- Cost 0: sending is free, so the learned gate can do whatever the heuristic
  does and should not trail it. The check fails when learned minus heuristic
  IQM reward is below zero.
- Held-out message budget: the matched random gate is a fair comparison only
  if it sends about as many messages as the learned gate on the held-out
  seeds. The check fails when the two differ by more than 5% of the learned
  gate's count.

| Layout | Cost 0: learned − heuristic | Passes | Message gap at 0 / 0.10 / 0.25 / 0.50 | Passes |
| --- | ---: | --- | --- | --- |
| Cramped Room | −0.24 (−0.96 to +0.48) | no | 2.0% / 3.3% / 1.6% / 4.1% | yes |

The cost-0 check fails on Coordination Ring, where the learned gate trails the
heuristic by 2.72 with an interval that excludes zero, and on Cramped Room,
where it trails by 0.24 within noise. On Coordination Ring the learned gate
sends 9.94 messages per episode at cost 0 against the heuristic's 27.84, so
it still stays silent at some conflicts where a free message would help.

The budget check fails on three layouts. On the calibration seeds the random
rate matches the learned gate's message count within 0.4 messages per
episode on every layout, but the learned gate's own count differs between
calibration and held-out seeds, for example 5.80 against 5.07 on Cramped
Corridor at cost 0.10. On Asymmetric Advantages the learned gate sends
exactly 3 messages on every seed and the random gate 3.34, a gap of 0.34
messages per episode.

### Coordination

The sweep also records completed orders, blocked moves and duplicate
commitments per episode, as defined in [What happened](#what-happened). Each
delivered soup is worth 20 reward (63 on Cramped Corridor), so orders follow
the reward results above. The message cost does not enter these
counts. Only the learned gate and its matched random gate change across
costs, because they are refit or recalibrated at each one.

The heuristic's episodes matched always-send's on all 500 held-out seeds,
apart from the message count. It sends whenever a message could change the
receiver's choice, and no other message changes behavior.

| Layout | Condition | Messages | Orders | Blocked moves | Duplicate commitments |
| --- | --- | ---: | ---: | ---: | ---: |
| Cramped Room | Silent | 0.00 | 10.23 | 78.71 | 37.15 |
| Cramped Room | Always send | 400.00 | 10.48 | 68.91 | 25.69 |
| Cramped Room | Heuristic | 38.49 | 10.48 | 68.91 | 25.69 |
| Cramped Room | Learned, cost 0.00 | 15.57 | 10.47 | 72.77 | 30.17 |
| Cramped Room | Learned, cost 0.10 | 13.36 | 10.49 | 73.88 | 28.33 |
| Cramped Room | Learned, cost 0.25 | 10.44 | 10.48 | 75.42 | 31.44 |
| Cramped Room | Learned, cost 0.50 | 3.55 | 10.40 | 77.54 | 35.98 |
| Coordination Ring | Silent | 0.00 | 7.10 | 184.28 | 25.32 |
| Coordination Ring | Always send | 400.00 | 7.54 | 191.77 | 11.38 |
| Coordination Ring | Heuristic | 27.84 | 7.54 | 191.77 | 11.38 |
| Coordination Ring | Learned, cost 0.00 | 9.94 | 7.40 | 192.63 | 18.30 |
| Coordination Ring | Learned, cost 0.10 | 7.77 | 7.38 | 191.22 | 19.33 |
| Coordination Ring | Learned, cost 0.25 | 6.46 | 7.40 | 189.70 | 20.07 |
| Coordination Ring | Learned, cost 0.50 | 4.78 | 7.36 | 190.43 | 20.72 |
| Forced Coordination | Silent | 0.00 | 14.00 | 0.00 | 0.00 |
| Forced Coordination | Always send | 400.00 | 14.00 | 0.00 | 0.00 |
| Forced Coordination | Heuristic | 0.00 | 14.00 | 0.00 | 0.00 |
| Forced Coordination | Learned, cost 0.00 | 0.00 | 14.00 | 0.00 | 0.00 |
| Forced Coordination | Learned, cost 0.10 | 0.00 | 14.00 | 0.00 | 0.00 |
| Forced Coordination | Learned, cost 0.25 | 0.00 | 14.00 | 0.00 | 0.00 |
| Forced Coordination | Learned, cost 0.50 | 0.00 | 14.00 | 0.00 | 0.00 |
| Asymmetric Advantages | Silent | 0.00 | 9.00 | 0.00 | 181.00 |
| Asymmetric Advantages | Always send | 400.00 | 8.00 | 0.00 | 16.50 |
| Asymmetric Advantages | Heuristic | 124.50 | 8.00 | 0.00 | 16.50 |
| Asymmetric Advantages | Learned, cost 0.00 | 3.00 | 9.00 | 0.00 | 178.00 |
| Asymmetric Advantages | Learned, cost 0.10 | 3.00 | 9.00 | 0.00 | 178.00 |
| Asymmetric Advantages | Learned, cost 0.25 | 3.00 | 9.00 | 0.00 | 178.00 |
| Asymmetric Advantages | Learned, cost 0.50 | 3.00 | 9.00 | 0.00 | 178.00 |
| Cramped Corridor | Silent | 0.00 | 3.00 | 327.27 | 41.89 |
| Cramped Corridor | Always send | 400.00 | 2.74 | 276.56 | 23.89 |
| Cramped Corridor | Heuristic | 25.11 | 2.74 | 276.56 | 23.89 |
| Cramped Corridor | Learned, cost 0.00 | 4.51 | 2.98 | 326.07 | 38.49 |
| Cramped Corridor | Learned, cost 0.10 | 4.00 | 2.98 | 326.32 | 38.87 |
| Cramped Corridor | Learned, cost 0.25 | 3.68 | 2.97 | 326.24 | 39.32 |
| Cramped Corridor | Learned, cost 0.50 | 3.28 | 2.96 | 325.89 | 39.64 |

Values are IQMs per episode. On Forced Coordination every paired difference
below is exactly zero, so it is left out of these tables. Paired differences
in IQM, with bootstrap 95% intervals, follow. Negative values mean fewer
events. The heuristic's differences from silence are the same at every cost:

| Layout | Heuristic − silent: blocked moves | Heuristic − silent: duplicate commitments |
| --- | ---: | ---: |
| Cramped Room | −9.80 (−11.04 to −8.53) | −11.46 (−16.00 to −6.82) |
| Coordination Ring | +7.48 (+1.96 to +12.74) | −13.94 (−14.80 to −13.15) |
| Asymmetric Advantages | +0.00 (+0.00 to +0.00) | −164.50 (−164.58 to −164.41) |
| Cramped Corridor | −50.71 (−59.93 to −41.22) | −18.00 (−18.96 to −16.99) |

Blocked moves, for the two original layouts. The `coordination` entries in
[learned-results.json](learned-results.json) hold the same comparisons for
the other layouts:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | −5.94 (−7.02 to −4.92) | +3.86 (+3.10 to +4.61) | −2.08 (−2.88 to −1.32) |
| Cramped Room | 0.10 | −4.83 (−5.90 to −3.81) | +4.97 (+3.96 to +5.87) | −1.56 (−2.34 to −0.77) |
| Cramped Room | 0.25 | −3.29 (−4.20 to −2.38) | +6.51 (+5.42 to +7.58) | −0.81 (−1.50 to −0.13) |
| Cramped Room | 0.50 | −1.17 (−2.00 to −0.34) | +8.63 (+7.44 to +9.87) | −0.43 (−1.15 to +0.33) |
| Coordination Ring | 0.00 | +8.34 (+3.38 to +13.47) | +0.86 (−3.10 to +4.84) | +5.35 (+1.93 to +9.08) |
| Coordination Ring | 0.10 | +6.94 (+1.99 to +12.03) | −0.55 (−4.84 to +3.60) | +4.38 (+0.91 to +8.06) |
| Coordination Ring | 0.25 | +5.42 (+0.32 to +10.30) | −2.07 (−6.68 to +2.00) | +3.23 (−0.44 to +6.84) |
| Coordination Ring | 0.50 | +6.15 (+1.31 to +10.99) | −1.34 (−5.98 to +3.04) | +4.78 (+0.63 to +8.73) |

Duplicate commitments:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | −6.98 (−11.82 to −1.96) | +4.48 (+3.38 to +5.71) | −2.77 (−5.86 to +0.70) |
| Cramped Room | 0.10 | −8.82 (−13.25 to −4.36) | +2.64 (+0.19 to +5.04) | −5.83 (−8.76 to −2.82) |
| Cramped Room | 0.25 | −5.71 (−10.13 to −1.25) | +5.75 (+2.48 to +8.92) | −4.36 (−7.60 to −1.41) |
| Cramped Room | 0.50 | −1.17 (−5.62 to +3.16) | +10.29 (+6.22 to +14.52) | −1.46 (−5.13 to +2.44) |
| Coordination Ring | 0.00 | −7.02 (−7.87 to −6.22) | +6.92 (+6.32 to +7.47) | −2.81 (−3.39 to −2.27) |
| Coordination Ring | 0.10 | −5.99 (−6.84 to −5.17) | +7.95 (+7.29 to +8.64) | −2.63 (−3.31 to −1.98) |
| Coordination Ring | 0.25 | −5.25 (−6.12 to −4.40) | +8.69 (+8.00 to +9.39) | −2.55 (−3.24 to −1.86) |
| Coordination Ring | 0.50 | −4.60 (−5.42 to −3.74) | +9.34 (+8.62 to +10.08) | −3.10 (−3.81 to −2.35) |

On Cramped Room, the heuristic cut both blocked moves (−9.80) and duplicate
commitments (−11.46). On Coordination Ring, it cut duplicate commitments
(−13.94) but added blocked moves (+7.48), so a receiver that gives way can
walk into its teammate's path. Unlike the pilot seeds, these held-out seeds
show no drop in blocked moves on Coordination Ring.

The learned gate moved the same counts as the heuristic, by less. On Cramped
Room it had fewer blocked moves than silence at every cost and fewer
duplicate commitments at every cost but 0.50. On Coordination Ring it had
fewer duplicate commitments than silence at every cost, and more blocked
moves. Against its matched random gate, it had fewer duplicate commitments
on Coordination Ring at every cost (−2.55 to −3.10) and on Cramped Room at
0.10 and 0.25, and fewer blocked moves on Cramped Room at costs up to 0.25.
On Coordination Ring it had more blocked moves than the random gate at three
of the four costs. Fewer duplicate commitments is consistent with its
reward gain over random coming from messages that stop both agents claiming
the same target, though these counts do not establish that. It sent 3.55 to 15.57 messages
per episode, against the heuristic's 38.49 and 27.84 (IQMs). The
`coordination` entry of each cost-sweep row in
[learned-results.json](learned-results.json) holds both statistics and every
pairwise comparison, including the random gates.

## Forced Coordination

Forced Coordination splits the kitchen with a counter. The left agent reaches
the onion and dish dispensers, and the right agent reaches the pots and the
serving window. Before counter handoffs, every condition scored 0 there. With
them, the team delivers 14 soups on every seed. Every condition earns exactly
280 reward on every seed, with no blocked moves and no duplicate commitments.
It runs in the heuristic and learned experiments
(`experiments.EXPERIMENT_LAYOUTS`), not the pilot.

The two agents never compete for the same target, because each one can reach
only its own half of the kitchen. The conflict rule never finds an eligible
conflict, so it sends nothing, and the learned gate has no training
decisions and also stays silent. Always-send pays for 400 messages that
change nothing. All paired differences among silent, the heuristic, the
learned gate and random sending are exactly zero.

This layout is a control: selective gates send nothing when there is nothing
to coordinate, which always-send cannot do. It does not test whether
intentions help with handoffs, such as telling the teammate an onion is on
its way. That would need messages that carry more than a claim on a target.

## Layouts where sending lowers reward

On Asymmetric Advantages and Cramped Corridor, the heuristic earned less
than silence at every cost, even at cost 0, so sending itself lowered reward.
The heuristic matched always-send reward on every seed here too. A soup is
worth 20 on Asymmetric Advantages but 63 on Cramped Corridor, whose layout
also has tomatoes and bonus orders the controller ignores. Cramped Corridor
rewards come in steps of 63, so its differences are noisy.

The learned gate learned to stay almost silent on both layouts. On
Asymmetric Advantages it sent 3 messages per episode at every cost, kept all
9 soups, and beat the heuristic by 20.00 to 80.75 adjusted reward. On
Cramped Corridor it sent 3 to 5 messages and beat the heuristic at every
cost by 15.12 to 24.74, with intervals that exclude zero. It never beat
silence, which is the best a gate can do on these layouts. It came within
1.50 of silence on Asymmetric Advantages. On Cramped Corridor it was within
noise of silence at costs 0 and 0.10 and trailed it by 3.23 and 4.95 at 0.25
and 0.50. On Asymmetric Advantages its matched random gate did as well
(within 0.17), so there it learned to send less, not which conflicts to
message. On Cramped Corridor it beat the matched random gate by 5.00 to 6.99
at costs up to 0.25.

### Why sending lowers reward here

The loss comes from a gap in the scripted controller, not from the message
itself. The controller has no task for putting an item down. An agent that
holds a dish while no pot is cooking or ready, or an onion while every pot
is full or cooking, has nothing to do and stands still. A message changes
which agent ends up holding the spare item, and where it stands.
[`diagnostics.py`](diagnostics.py) measures this on the 500 held-out seeds
([diagnostics-results.json](diagnostics-results.json)):

| Layout | Dish, silent | Dish, heuristic | Onion, silent | Onion, heuristic |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 7.4% | 10.1% | 19.1% | 19.2% |
| Coordination Ring | 9.8% | 7.1% | 0.0% | 0.0% |
| Forced Coordination | 0.0% | 0.0% | 0.0% | 0.0% |
| Asymmetric Advantages | 23.8% | 44.2% | 0.0% | 0.0% |
| Cramped Corridor | 1.4% | 10.3% | 0.0% | 0.0% |

Values are the share of agent decisions in which the agent holds that item
and has no task. Cramped Room has one pot, so an agent often fetches an
onion that its teammate's onion makes unnecessary, then holds it until the
pot is free again.

On Asymmetric Advantages, one agent does all the cooking in both conditions
while the other holds a dish. Under silence, player 0 delivers all 4,500
soups across the 500 seeds. With messages, both agents wait at the first
cooking pot with a dish and take turns giving way, since the sender
alternates each tick. Player 1 plates that soup, player 0 is left holding
its dish, and player 1 delivers 3,750 of the 4,000 soups. Player 1 is slower on its own: on
seed 2000 it delivers one soup every 50 ticks against player 0's 41 under
silence, which costs one soup per episode. On Cramped Corridor, an
agent holding a dish parks next to the serving window in the one-tile
corridor, and its teammate cannot get past to deliver.

Freezes also happen on Cramped Room and Coordination Ring, so they shape
those results too. Giving the controller a way to set a spare item down
would change every result in this README.

## Controller variants (exploratory)

The freezes above come from two gaps in the scripted controller. `Controller`
takes two options that close them. Both default to off, and every result
above uses the default.

- `set_down`: an agent holding an onion or dish it cannot use puts it on the
  nearest empty counter, and agents pick such items up when they can use
  them.
- `fetch_limit`: an agent fetches an onion or dish only while the items
  already held or on counters fall short of what the pots need. It reads
  the teammate's held item, which is much of what a message tells the
  receiver.

[`controller_variants.py`](controller_variants.py) reruns silent,
always-send and the heuristic on the held-out seeds under each combination
([controller-variants-results.json](controller-variants-results.json)). It
does not refit the learned gate. Heuristic minus silent, IQM team reward
with paired bootstrap 95% intervals:

| Layout | Default | `set_down` | `fetch_limit` | Both |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | +5.12 (+2.88 to +7.28) | +9.92 (+7.44 to +12.40) | +0.48 (+0.00 to +2.00) | +0.24 (+0.00 to +1.76) |
| Coordination Ring | +8.88 (+6.00 to +11.92) | +5.68 (+2.88 to +8.32) | +2.96 (+0.48 to +5.84) | +2.96 (+0.48 to +5.84) |
| Forced Coordination | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| Asymmetric Advantages | −20.00 (−20.00 to −20.00) | +20.00 (+20.00 to +20.00) | +30.00 (+28.24 to +31.60) | +0.00 (+0.00 to +0.00) |
| Cramped Corridor | −16.38 (−20.92 to −10.08) | +0.25 (+0.00 to +5.29) | +0.00 (+0.00 to +1.01) | +0.00 (+0.00 to +1.01) |

IQM silent reward under each variant:

| Layout | Default | `set_down` | `fetch_limit` | Both |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 204.56 | 184.96 | 200.00 | 200.00 |
| Coordination Ring | 141.92 | 156.16 | 162.96 | 162.96 |
| Forced Coordination | 280.00 | 280.00 | 280.00 | 280.00 |
| Asymmetric Advantages | 180.00 | 240.00 | 260.00 | 300.00 |
| Cramped Corridor | 189.00 | 189.00 | 189.00 | 189.00 |

With both options, freezes almost vanish (at most 3.0% of decisions) and
the heuristic's gain over silence shrinks to +2.96 (+0.48 to +5.84) on
Coordination Ring. On every other layout it is within 0.25 of zero. A likely
reason is that the fetch limit reads the teammate's held item, so an agent
skips a dish or onion its teammate already covers, which is the duplicate
fetching a message would otherwise prevent. This is an interpretation, not
a tested cause: with `fetch_limit` alone, sending still helps on Asymmetric
Advantages (+30.00). With `set_down` alone, freezes mostly vanish and
sending helps on Cramped Room, Coordination Ring and Asymmetric Advantages.
Whether sending helps, hurts or barely matters therefore depends on the
controller. These comparisons use the 500 held-out seeds. The committed
default keeps the original controller.

## 2v2 eavesdropping (exploratory)

[`versus.py`](versus.py) puts two teams of two in one kitchen
([`layouts/versus.layout`](layouts/versus.layout)). Team A (players 0 and 1)
works the top half and team B (players 2 and 3) the bottom half. Each half
has its own onion dispenser, dish dispenser and serving window. The two pots
sit in the counter between the halves, so both teams can cook in them and
whoever plates a soup can deliver it.

Team A runs the usual tick with a send gate. Team B runs the same scripted
controller, never sends, and follows one fixed rule. Each of team A's
messages is overheard with probability `p`. When team B overhears a
`plate_soup` or `start_soup` intent for a pot one of its agents can reach
within the announcer's steps plus 2, that agent fetches a dish if it has none
and plates that soup first. Each tick, team A's sender decides, the gate
decides, team A's receiver decides, the leak is drawn, team B reacts and
decides, and then all four actions are applied together. Leaks come from
their own random stream, drawn every tick, so runs that differ only in the
gate or in `p` stay identical until their actions diverge.

**Deviations from the simulator's default tick.** `versus.py` resolves
each tick differently from `OvercookedGridworld.get_state_transition` in
two ways, both to keep the teams on equal terms:

1. **Per-pair collisions.** By default the simulator cancels every
   player's move when any pair collides. On this mirrored layout one team's
   collision then cancels the other team's back-off step and the reverse,
   and 5 of the first 12 silent seeds froze for the whole episode.
   `versus.py` cancels only the moves of the players that collide (same
   tile or swapped tiles), repeating the check when a held player blocks
   someone else. Held players still turn toward their attempted move. With
   two players this is the simulator's own rule.
2. **Seeded coin at a contested pot.** By default the simulator applies
   interacts in player order, so team A would win every soup both teams
   plate on the same tick. When players from both teams interact with the
   same pot on one tick, a coin drawn from the episode seed picks which
   team's interacts go through. The other team's become STAY.

### Does an overheard message cost a soup?

Always-send on the 500 held-out seeds (2000–2499), with silent as a
reference. Own reward is team A's. Values are IQMs per episode, with the
mean in parentheses:

| Condition | Own reward | Opponent reward | Messages | Overheard | Snipes | Soups stolen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Silent | 119.68 (118.60) | 117.44 (116.84) | 0 | 0 | 0 | 0 |
| Always send, p = 0 | 134.40 (133.08) | 100.72 (101.16) | 400 | 0% | 0 | 0 |
| Always send, p = 0.25 | 127.36 (128.76) | 97.28 (96.40) | 400 | 24.9% | 10.47 | 2.42 |
| Always send, p = 0.5 | 124.56 (124.04) | 93.20 (93.68) | 400 | 50.0% | 11.07 | 2.46 |
| Always send, p = 1 | 120.48 (119.52) | 92.32 (91.32) | 400 | 100% | 10.93 | 2.51 |

A snipe is an overheard message that sent an opponent after a soup. A soup
is stolen when that opponent plates it.

Paired differences in IQM own reward, with bootstrap 95% intervals and the
mean difference:

| Comparison | IQM difference | Mean difference |
| --- | ---: | ---: |
| p = 1 − p = 0 | −13.92 (−18.00 to −9.60) | −13.56 (−17.44 to −9.64) |
| p = 0 − silent | +14.72 (+10.08 to +18.96) | +14.48 (+10.28 to +18.56) |
| p = 1 − silent | +0.80 (−3.52 to +4.96) | +0.92 (−3.48 to +5.24) |

**Go/no-go.** The criterion is GO if the leak cost at p = 1 (always-send at
p = 1 minus p = 0) is at least half the benefit of talking (always-send at
p = 0 minus silent), with the leak cost's interval excluding zero. The leak
costs 13.92 (−18.00 to −9.60) against a benefit of 14.72, 95% of it, so
it is a GO. An earlier bar of one soup (20 reward) per episode was dropped
because it exceeds the whole benefit of talking on this layout.

Full eavesdropping costs team A 0.7 soups per episode and wipes out the
whole gain from talking: with every message overheard, always-send is
within noise of silence. The
opponent does not profit. It steals 2.5 soups per episode but delivers
fewer in total (−8.40, −12.64 to −4.64), because a sniping agent leaves its
own cooking to chase the announced pot. In every condition agents spend
much of the episode holding a dish with nothing to do, the controller gap
described in [Why sending lowers reward here](#why-sending-lowers-reward-here).
See [versus-results.json](versus-results.json) for per-seed metrics and
every comparison.

### Learned gate under eavesdropping

[`versus_learned.py`](versus_learned.py) refits the learned gate for every
pair of message cost and leak rate `p`. The features and the backward
induction are the ones in [Q update](#q-update). The episodes run in the
2v2 kitchen at leak rate `p`, and the reward the fit sees is team A's own
reward. Training uses seeds 1000–1999 (about 20,000 paired decisions per
`p`), the matched random gate is calibrated on seeds 100–199, and every
condition is scored on the held-out seeds 2000–2499. Gate E (approximate
Q) is not in this repository, so its 2v2 results are still pending.

**One decision per announcement.** Most eligible conflicts here are
`plate_soup`: an agent with a dish waits at a cooking pot and announces the
same target tick after tick. One overheard repeat is enough to start a
snipe. A first fit that treated each tick as its own decision (kept below
for comparison) could not see that cost: its paired replay changed one tick
while the next repeats still went out, so staying silent once rarely
stopped a snipe. Its message count did not fall as `p` rose.

A decision now covers an announcement: one agent's run of sender ticks with
the same task and target, ending on its first sender tick with a different
intent. A paired replay flips the choice for every repeat of the probed
announcement, and the transition runs to the next announcement by either
agent. The gate acts the same way. It decides at an announcement's first
eligible tick and repeats that choice for the rest of the announcement.
This is simpler than adding a "same target as my last message" feature,
and it matches the probe exactly: the gate decides only where the fit has
decisions, so every Q value it reads was fitted on the same kind of
choice. A per-tick gate with that feature would decide at repeat ticks
that the announcement probe never flips. The matched random gate also
draws once per announcement.

An announcement can send many messages, so the cost is no longer charged
once on the send branch. Every message in a replay window, the probed
announcement's repeats and the other agent's, is taken off that tick's
reward, and the policy is fit with no separate cost. With one message per
decision, as in the two-player fit, the two are the same.

One cost and leak rate took 138 seconds of replay collection per `p` and
93 seconds per cost on 7 workers, so the full grid of 4 costs and 4 leak
rates took 30 minutes.

![Own orders and messages against the leak rate, one line per gate](figures/versus-leak-sweep.png)

Shaded bands are bootstrap 95% intervals for each gate's IQM. The
per-tick fit's figure is
[figures/versus-leak-sweep-per-tick.png](figures/versus-leak-sweep-per-tick.png).

The primary comparison is learned minus heuristic own orders at `p = 1`,
paired IQM differences with bootstrap 95% intervals and the mean difference
in parentheses:

| Cost | Learned − heuristic | Learned − random | Learned − silent | Per tick: learned − heuristic |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | +0.03 (−0.22 to +0.27) (+0.12) | +0.08 (−0.08 to +0.27) (+0.18) | +0.22 (−0.00 to +0.46) (+0.35) | +0.06 (−0.18 to +0.26) (+0.09) |
| 0.10 | +0.03 (−0.22 to +0.24) (+0.05) | +0.06 (−0.10 to +0.24) (+0.11) | +0.21 (−0.02 to +0.44) (+0.29) | −0.04 (−0.26 to +0.18) (+0.06) |
| 0.25 | −0.10 (−0.36 to +0.14) (−0.03) | +0.04 (−0.12 to +0.24) (+0.13) | +0.09 (−0.12 to +0.33) (+0.21) | −0.17 (−0.44 to +0.06) (−0.15) |
| 0.50 | −0.08 (−0.34 to +0.13) (−0.08) | +0.12 (−0.03 to +0.28) (+0.15) | +0.10 (−0.10 to +0.30) (+0.16) | −0.15 (−0.41 to +0.07) (−0.24) |

With every message overheard, the learned gate delivers as many soups as
the heuristic at every cost, under either decision scope. In own adjusted
reward it leads the heuristic by +16.09 (+10.76 to +20.85) at cost 0.50,
with 20.42 messages per episode against 57.75, and is within noise of it
at the lower costs.

The learned gate's IQM messages per episode, by leak rate, and the paired
difference between `p = 1` and `p = 0`:

| Cost | p = 0 | p = 0.25 | p = 0.5 | p = 1 | p = 1 − p = 0 | Per tick: p = 1 − p = 0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 49.09 | 47.41 | 48.89 | 43.58 | −5.51 (−6.65 to −4.36) | +1.88 (+0.76 to +3.02) |
| 0.10 | 44.90 | 42.70 | 43.04 | 40.03 | −4.88 (−5.98 to −3.78) | +3.21 (+2.14 to +4.27) |
| 0.25 | 38.32 | 37.90 | 36.34 | 35.54 | −2.79 (−3.79 to −1.79) | −2.56 (−3.39 to −1.75) |
| 0.50 | 22.38 | 26.37 | 23.57 | 20.42 | −1.96 (−2.83 to −1.17) | −0.76 (−1.23 to −0.31) |

With one decision per announcement, the gate sends fewer messages at
`p = 1` than at `p = 0` at every cost, by 7% to 11%, and the intervals
exclude zero. The decline is not monotone in `p` at every cost: at 0.50 the
gate sends most at `p = 0.25`. Some of the drop comes from the episodes
rather than the gate: the heuristic, which ignores `p`, sends 59.24
messages at `p = 0` and 57.75 at `p = 1`. Under the per-tick fit the gate
sent more at `p = 1` at costs 0 and 0.10.

Against its matched random gate, the per-announcement gate gains own
orders at five of the twelve cells with `p` below 1, for example +0.30
(+0.12 to +0.44) at `p = 0` and cost 0, and own adjusted reward at five,
up to +6.01 (+2.31 to +8.89). The per-tick gate beat its random gate
nowhere. At `p = 1` no learned − random interval excludes zero. At
`p = 1` the opponent steals an IQM of 1.37 to 1.98 soups per episode from
the learned gate, depending on the cost, against 2.24 from the heuristic
(not a paired comparison).

The per-announcement results are in
[versus-learned-results.json](versus-learned-results.json). The per-tick
fit's are in
[versus-learned-per-tick-results.json](versus-learned-per-tick-results.json)
and are reproduced by `versus_learned.py --decision tick`.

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
layout's training replays, the same ones `experiments.py learned` uses, which
takes about 7 minutes per layout. They are cached in `.viewer-cache/`, under
a name that records the training seeds and probe count, so changing either
collects them again. Starting settings can be put in the URL, for example
`?layout=cramped_room&seed=2000&left=heuristic&right=learned&cost=0.5&tick=120`.

## Code

| File | What it does |
| --- | --- |
| [`pilot.py`](pilot.py) | Scripted controller (including counter handoffs), the silent, always-send and heuristic gates, and the episode loop. Runs the silent vs always-send pilot. |
| [`learned.py`](learned.py) | Paired replay and the finite-horizon Q fit for the learned gate. |
| [`experiments.py`](experiments.py) | Random baselines and their calibration, IQM and bootstrap statistics, the heuristic and cost-sweep experiments, and the learned gate's checks. |
| [`diagnostics.py`](diagnostics.py) | Counts agent decisions frozen holding a dish or an onion, and deliveries by agent, for silent and the heuristic. |
| [`controller_variants.py`](controller_variants.py) | Reruns the baselines with each combination of the `set_down` and `fetch_limit` controller options. |
| [`versus.py`](versus.py) | 2v2 eavesdropping: the four-player episode loop, leaks and the opponent's snipe rule. |
| [`test_versus.py`](test_versus.py) | Unit tests for the snipe rule, collision handling, contested pots and leak pairing. |
| [`versus_learned.py`](versus_learned.py) | Refits the learned gate per message cost and leak rate in the 2v2 kitchen and scores every gate. |
| [`versus_plots.py`](versus_plots.py) | Draws own orders and messages against the leak rate from `versus-learned-results.json`. |
| [`test_versus_learned.py`](test_versus_learned.py) | Tests for 2v2 replays: team A's reward, per-announcement decisions and probes, per-message cost in the Q targets, and that replay collection does not depend on the worker pool. |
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
.venv/bin/python experiments.py learned --workers 2 --output /tmp/overcooked-learned.json
cmp learned-results.json /tmp/overcooked-learned.json
.venv/bin/python plots.py --results learned-results.json --output figures/cost-sweep.png
.venv/bin/python diagnostics.py --output /tmp/overcooked-diagnostics.json
cmp diagnostics-results.json /tmp/overcooked-diagnostics.json
.venv/bin/python controller_variants.py --output /tmp/overcooked-variants.json
cmp controller-variants-results.json /tmp/overcooked-variants.json
.venv/bin/python versus.py --workers 3 --output /tmp/overcooked-versus.json
cmp versus-results.json /tmp/overcooked-versus.json
.venv/bin/python versus_learned.py --workers 7 --output /tmp/overcooked-versus-learned.json
cmp versus-learned-results.json /tmp/overcooked-versus-learned.json
.venv/bin/python versus_learned.py --workers 7 --decision tick --output /tmp/overcooked-versus-tick.json
cmp versus-learned-per-tick-results.json /tmp/overcooked-versus-tick.json
.venv/bin/python versus_plots.py
.venv/bin/python versus_plots.py --results versus-learned-per-tick-results.json --output figures/versus-leak-sweep-per-tick.png
```

The learned sweep takes about 77 minutes with `--workers 2`, one layout per
process. The worker count does not change the results. The variants
comparison takes about 25 minutes and the rest a few minutes each. The
versus run takes about a minute with `--workers 3`, and each 2v2 learned
sweep about 30 minutes with `--workers 7`.

[`pilot-results.json`](pilot-results.json) contains both conditions' metrics
for each seed and one controlled trace per map.

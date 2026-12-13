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
A second learned gate, which fits a linear model over richer features
(teammate distance and path crossings), matches or beats the heuristic at
every cost on every layout (see [Linear gate](#linear-gate)).

## What we built

[`pilot.py`](experiments/pilot.py) runs two scripted agents in Overcooked-AI. The agents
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
The [saved traces](results/pilot-results.json) show decisions from the same state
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
+14.90 (+5.10 to +25.31). See [heuristic-results.json](results/heuristic-results.json)
for per-seed metrics, both statistics and the calibration rates.

## Learned sending

The learned policy uses the same send decision as the other policies. At a
potential conflict, its inputs are the sender's task, its distance to the
target, how many steps sooner it can get there than the teammate, and the
number of ticks left in the episode. The gate stays silent on the final tick,
when an eligible message cannot change team reward.

### Q update

The policy is fit with undiscounted, finite-horizon Q-learning over the send
gate's decisions ([`learned.py`](experiments/learned.py)). A decision is one eligible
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

### Linear gate

The table above can only use what fits in a small lookup: the task, capped
distance and lead. The proposal also called for the teammate's distance and
whether the two agents' paths cross, and for approximate Q-learning with
learned weights. The linear gate (`fit_linear_send_policy` in
[`learned.py`](experiments/learned.py)) does both. At each eligible conflict it describes
the situation with:

- the sender's task (one indicator per task)
- the sender's distance to its target and its lead over the teammate, each
  divided by 10
- the Manhattan distance to the teammate, divided by 10
- path overlap: tiles shared by the two agents' shortest paths to the
  sender's target, divided by 10
- whether the sender's shortest path runs through the teammate's tile
- the teammate's held item (one indicator per item)
- ticks left, ticks left squared, and a constant

It is trained on the same paired replays as the table, with the same targets,
by fitted Q-iteration: compute targets from the current weights, refit one
ridge regression for sending and one for staying silent (penalty 1.0), and
repeat until the largest change in any target is below 0.001, up to 500
rounds. The fit converged on every layout and cost. A linear model gives a
value for any situation, so the gate needs no baseline for unseen
successors. It sends when its predicted value for sending, minus the message
cost, beats its predicted value for staying silent. It gets its own matched
random gate, calibrated the same way.

## Orders completed

Adjusted reward subtracts a message cost we choose, so a gate that sends less
scores higher on it partly by construction. Completed orders depend only on
what the agents did, so [`metrics.py`](experiments/metrics.py) reports them as the
outcome measure ([orders-results.json](results/orders-results.json)). Orders are whole
numbers and most episodes tie, so these are means over the 500 held-out
seeds, with paired bootstrap 95% intervals.

![Orders completed against messages sent, by layout](figures/orders-vs-messages.png)

Each filled point is a fixed gate. Each solid line is a learned gate across
the four message costs, and the dashed line in the same color is its matched
random gate. Up and to the left is better: more orders from fewer messages.

The linear gate in orders per episode:

| Layout | Cost | Linear − silent | Linear − heuristic | Linear − matched random | Linear vs silent: wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | +0.16 (+0.09 to +0.23) | +0.01 (−0.00 to +0.03) | +0.02 (−0.01 to +0.05) | 155 / 256 / 89 |
| Cramped Room | 0.10 | +0.16 (+0.09 to +0.23) | +0.01 (−0.02 to +0.03) | +0.04 (+0.00 to +0.08) | 150 / 262 / 88 |
| Cramped Room | 0.25 | +0.11 (+0.04 to +0.18) | −0.04 (−0.06 to −0.01) | +0.05 (−0.00 to +0.11) | 151 / 243 / 106 |
| Cramped Room | 0.50 | +0.15 (+0.08 to +0.22) | +0.00 (−0.02 to +0.03) | +0.15 (+0.09 to +0.21) | 150 / 265 / 85 |
| Coordination Ring | 0.00 | +0.48 (+0.36 to +0.60) | +0.06 (−0.00 to +0.12) | +0.20 (+0.12 to +0.27) | 239 / 149 / 112 |
| Coordination Ring | 0.10 | +0.46 (+0.34 to +0.59) | +0.04 (−0.02 to +0.11) | +0.24 (+0.16 to +0.32) | 238 / 143 / 119 |
| Coordination Ring | 0.25 | +0.46 (+0.35 to +0.59) | +0.05 (−0.03 to +0.12) | +0.37 (+0.28 to +0.47) | 229 / 149 / 122 |
| Coordination Ring | 0.50 | +0.29 (+0.19 to +0.39) | −0.13 (−0.24 to −0.02) | +0.26 (+0.17 to +0.35) | 171 / 236 / 93 |
| Asymmetric Advantages | 0.00 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Asymmetric Advantages | 0.10 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Asymmetric Advantages | 0.25 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Asymmetric Advantages | 0.50 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Cramped Corridor | 0.00 | +0.03 (+0.00 to +0.06) | +0.27 (+0.17 to +0.37) | +0.13 (+0.09 to +0.17) | 31 / 452 / 17 |
| Cramped Corridor | 0.10 | +0.03 (+0.00 to +0.05) | +0.27 (+0.17 to +0.36) | +0.09 (+0.06 to +0.13) | 22 / 468 / 10 |
| Cramped Corridor | 0.25 | +0.02 (+0.01 to +0.04) | +0.26 (+0.16 to +0.36) | +0.06 (+0.03 to +0.09) | 13 / 483 / 4 |
| Cramped Corridor | 0.50 | +0.03 (+0.01 to +0.05) | +0.27 (+0.17 to +0.37) | +0.06 (+0.03 to +0.08) | 16 / 480 / 4 |

- Talking adds orders only on the two shared kitchens. On Coordination Ring
  the linear gate completes about 0.46 more orders per episode than silence
  at costs 0 to 0.25 (+6.5%) and wins about twice as many episodes as it
  loses. On Cramped Room the gain is about 0.15 orders (+1.5%). Always-send
  with free messages gains no more (+0.15 and +0.42), so this is the most
  communication can add to these controllers.
- The linear gate completes as many orders as the heuristic on both shared
  kitchens with 40–80% of its messages, but not more. At cost 0.50 on
  Coordination Ring it sends 3.1 messages per episode and completes 0.13
  fewer orders than the heuristic. Its lead over the heuristic in adjusted
  reward on these kitchens comes from the message charge, not from more
  orders.
- It beats its matched random gate in orders at every cost on Coordination
  Ring (+0.20 to +0.37) and Cramped Corridor, and at 0.50 on Cramped Room.
  Sending the same number of messages at its chosen conflicts completes more
  orders than sending them at random ones.
- Where talking hurts, it avoids the loss. The heuristic completes 1 fewer
  order in every episode on Asymmetric Advantages and 0.24 fewer per episode
  on Cramped Corridor (−8.4%). The linear gate loses none on either.

## Cost sweep

All five conditions are scored on the same 500 held-out seeds at each message
cost. Adjusted reward is team reward minus the cost times messages sent, per
episode. Silent, always-send and the heuristic do not change with cost, so only
their adjusted reward moves. Both learned gates are refit for each cost.

![IQM adjusted reward against message cost for each condition](figures/cost-sweep.png)

Shaded bands are bootstrap 95% intervals for each condition's IQM.
Always-send pays for 400 messages per episode and leaves the plotted range
by a cost of 0.10.

`plots.py` draws three more figures in the same layout:
[blocked moves](figures/blocked-moves.png),
[duplicate commitments](figures/duplicate-commitments.png) and
[messages per episode](figures/messages.png). Silent, always-send and the
heuristic are flat because their episodes do not depend on the message cost.

| Layout | Cost | Silent | Always send | Heuristic | Learned (table) | Learned (linear) | Table messages | Linear messages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | 204.56 | 209.68 | 209.68 | 209.44 | 209.76 | 15.57 | 31.14 |
| Cramped Room | 0.10 | 204.56 | 169.68 | 205.85 | 208.49 | 207.25 | 13.36 | 22.74 |
| Cramped Room | 0.25 | 204.56 | 109.68 | 200.10 | 206.91 | 206.60 | 10.44 | 11.92 |
| Cramped Room | 0.50 | 204.56 | 9.68 | 190.51 | 206.05 | 206.57 | 3.55 | 6.02 |
| Coordination Ring | 0.00 | 141.92 | 150.80 | 150.80 | 148.08 | 150.88 | 9.94 | 17.10 |
| Coordination Ring | 0.10 | 141.92 | 110.80 | 147.93 | 146.88 | 149.37 | 7.77 | 13.30 |
| Coordination Ring | 0.25 | 141.92 | 50.80 | 143.62 | 146.21 | 149.35 | 6.46 | 6.88 |
| Coordination Ring | 0.50 | 141.92 | −49.20 | 136.44 | 144.81 | 146.08 | 4.78 | 2.95 |
| Forced Coordination | 0.00 | 280.00 | 280.00 | 280.00 | 280.00 | 280.00 | 0.00 | 0.00 |
| Forced Coordination | 0.10 | 280.00 | 240.00 | 280.00 | 280.00 | 280.00 | 0.00 | 0.00 |
| Forced Coordination | 0.25 | 280.00 | 180.00 | 280.00 | 280.00 | 280.00 | 0.00 | 0.00 |
| Forced Coordination | 0.50 | 280.00 | 80.00 | 280.00 | 280.00 | 280.00 | 0.00 | 0.00 |
| Asymmetric Advantages | 0.00 | 180.00 | 160.00 | 160.00 | 180.00 | 180.00 | 3.00 | 0.00 |
| Asymmetric Advantages | 0.10 | 180.00 | 120.00 | 147.55 | 179.70 | 180.00 | 3.00 | 0.00 |
| Asymmetric Advantages | 0.25 | 180.00 | 60.00 | 128.88 | 179.25 | 180.00 | 3.00 | 0.00 |
| Asymmetric Advantages | 0.50 | 180.00 | −40.00 | 97.75 | 178.50 | 180.00 | 3.00 | 0.00 |
| Cramped Corridor | 0.00 | 189.00 | 172.62 | 172.62 | 187.74 | 189.00 | 4.51 | 5.52 |
| Cramped Corridor | 0.10 | 189.00 | 132.62 | 169.96 | 187.19 | 188.51 | 4.00 | 3.39 |
| Cramped Corridor | 0.25 | 189.00 | 72.62 | 165.97 | 185.77 | 188.29 | 3.68 | 1.46 |
| Cramped Corridor | 0.50 | 189.00 | −27.38 | 159.32 | 184.05 | 188.39 | 3.28 | 0.09 |

Values are IQM adjusted reward, and the last two columns are the learned
gates' IQM messages per episode. At every cost the heuristic sends a mean of 42.08
messages per episode on Cramped Room and 27.89 on Coordination Ring (IQMs
38.49 and 27.84).

Paired differences in IQM adjusted reward for the table gate, with
bootstrap 95% intervals:

| Layout | Cost | Table − silent | Table − heuristic | Table − random | Heuristic − silent |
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
both. See [learned-results.json](results/learned-results.json) for every pairwise
comparison, both statistics and per-seed metrics.

The same differences for the linear gate. "Random" is now the random gate
matched to the linear gate's budget, and the last column compares the two
learned gates:

| Layout | Cost | Linear − silent | Linear − heuristic | Linear − random | Linear − table |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | +5.20 (+2.96 to +7.36) | +0.08 (−0.24 to +0.40) | +0.68 (−0.08 to +1.50) | +0.32 (−0.40 to +1.04) |
| Cramped Room | 0.10 | +2.69 (+0.34 to +5.02) | +1.41 (+0.92 to +1.86) | +1.50 (+0.14 to +2.87) | −1.24 (−2.77 to +0.35) |
| Cramped Room | 0.25 | +2.04 (−0.37 to +4.34) | +6.50 (+5.77 to +7.19) | +3.16 (+1.37 to +4.89) | −0.31 (−2.22 to +1.67) |
| Cramped Room | 0.50 | +2.01 (−0.13 to +4.14) | +16.05 (+14.60 to +17.61) | +4.41 (+2.75 to +6.10) | +0.51 (−1.50 to +2.56) |
| Coordination Ring | 0.00 | +8.96 (+6.16 to +12.00) | +0.08 (−1.20 to +1.44) | +3.51 (+1.97 to +5.09) | +2.80 (+1.12 to +4.48) |
| Coordination Ring | 0.10 | +7.45 (+4.72 to +10.47) | +1.44 (+0.16 to +2.79) | +4.42 (+2.90 to +6.09) | +2.50 (+0.64 to +4.34) |
| Coordination Ring | 0.25 | +7.44 (+4.70 to +10.37) | +5.73 (+4.25 to +7.30) | +7.64 (+5.84 to +9.59) | +3.14 (+1.24 to +5.11) |
| Coordination Ring | 0.50 | +4.16 (+1.71 to +6.82) | +9.64 (+7.52 to +11.64) | +5.61 (+3.85 to +7.54) | +1.27 (−0.96 to +3.47) |
| Asymmetric Advantages | 0.00 | +0.00 (+0.00 to +0.00) | +20.00 (+20.00 to +20.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| Asymmetric Advantages | 0.10 | +0.00 (+0.00 to +0.00) | +32.45 (+32.39 to +32.51) | +0.00 (+0.00 to +0.00) | +0.30 (+0.30 to +0.30) |
| Asymmetric Advantages | 0.25 | +0.00 (+0.00 to +0.00) | +51.12 (+50.99 to +51.28) | +0.00 (+0.00 to +0.00) | +0.75 (+0.75 to +0.75) |
| Asymmetric Advantages | 0.50 | +0.00 (+0.00 to +0.00) | +82.25 (+81.97 to +82.56) | +0.00 (+0.00 to +0.00) | +1.50 (+1.50 to +1.50) |
| Cramped Corridor | 0.00 | +0.00 (+0.00 to +3.02) | +16.38 (+10.58 to +21.42) | +11.03 (+8.54 to +13.45) | +1.26 (+0.00 to +5.80) |
| Cramped Corridor | 0.10 | −0.49 (−0.57 to +2.18) | +18.55 (+12.80 to +23.56) | +9.02 (+6.61 to +10.94) | +1.32 (−0.04 to +5.53) |
| Cramped Corridor | 0.25 | −0.71 (−0.86 to +1.52) | +22.32 (+16.67 to +27.29) | +7.09 (+5.17 to +8.87) | +2.52 (+0.43 to +6.45) |
| Cramped Corridor | 0.50 | −0.61 (−0.89 to +1.78) | +29.07 (+23.50 to +34.08) | +5.55 (+3.80 to +7.24) | +4.33 (+1.56 to +8.25) |

The linear gate never trails the heuristic: it ties it at cost 0 on Cramped
Room and Coordination Ring (+0.08 on both, intervals spanning zero) while
sending fewer messages (31.14 and 17.10 per episode against the heuristic's
38.49 and 27.84), and leads it at every other cost and layout. On
Coordination Ring it beats the table gate at costs 0 to 0.25 (+2.50 to
+3.14), and on Cramped Corridor at 0.25 and 0.50 by sending almost nothing.
On Asymmetric Advantages it learns to stay fully silent, which is the best
policy there, while the table gate still sends 3 messages per episode. On
Cramped Room the two learned gates are within noise of each other at every
cost. Against its matched random gate it is ahead at every cost on
Coordination Ring and Cramped Corridor, and from cost 0.10 on Cramped Room;
at cost 0 on Cramped Room the interval includes zero (+0.68, −0.08 to +1.50).
Against silence it gains +4.16 to +8.96 on Coordination Ring and is within
about 1 of silence on Cramped Corridor, the layout where sending hurts.

### Checks

Each layout's entry in [learned-results.json](results/learned-results.json) has a
`checks` entry, and the experiment prints any that fail.

- Cost 0: sending is free, so the learned gate can do whatever the heuristic
  does and should not trail it. The check fails when learned minus heuristic
  IQM reward is below zero.
- Held-out message budget: the matched random gate is a fair comparison only
  if it sends about as many messages as the learned gate on the held-out
  seeds. The check fails when the two differ by more than 5% of the learned
  gate's count.

| Layout | Gate | Cost 0: gate − heuristic | Passes | Message gap at 0 / 0.10 / 0.25 / 0.50 | Passes |
| --- | --- | ---: | --- | --- | --- |
| Cramped Room | Table | −0.24 (−0.96 to +0.48) | no | 2.0% / 3.3% / 1.6% / 4.1% | yes |
| Cramped Room | Linear | +0.08 (−0.24 to +0.40) | yes | 2.3% / 1.7% / 5.3% / 1.2% | no |
| Coordination Ring | Table | −2.72 (−4.40 to −1.04) | no | 5.2% / 0.1% / 1.3% / 9.8% | no |
| Coordination Ring | Linear | +0.08 (−1.20 to +1.44) | yes | 2.3% / 0.4% / 2.9% / 4.3% | yes |
| Forced Coordination | Table | +0.00 (+0.00 to +0.00) | yes | 0.0% / 0.0% / 0.0% / 0.0% | yes |
| Forced Coordination | Linear | +0.00 (+0.00 to +0.00) | yes | 0.0% / 0.0% / 0.0% / 0.0% | yes |
| Asymmetric Advantages | Table | +20.00 (+20.00 to +20.00) | yes | 11.4% / 11.4% / 11.4% / 11.4% | no |
| Asymmetric Advantages | Linear | +20.00 (+20.00 to +20.00) | yes | 0.0% / 0.0% / 0.0% / 0.0% | yes |
| Cramped Corridor | Table | +15.12 (+8.32 to +20.16) | yes | 7.2% / 16.1% / 6.0% / 9.7% | no |
| Cramped Corridor | Linear | +16.38 (+10.58 to +21.42) | yes | 5.6% / 18.3% / 27.9% / 15.4% | no |

Both checks are run for each learned gate.

The table gate fails the cost-0 check on Coordination Ring, where it trails
the heuristic by 2.72 with an interval that excludes zero, and on Cramped
Room, where it trails by 0.24 within noise. On Coordination Ring it sends
9.94 messages per episode at cost 0 against the heuristic's 27.84, so it
still stays silent at some conflicts where a free message would help. The
linear gate passes the cost-0 check on every layout.

The budget check fails for the table gate on three layouts and for the
linear gate on two. On the calibration seeds the random rate matches each
learned gate's message count within 0.4 messages per episode on every
layout, but a learned gate's own count differs between calibration and
held-out seeds, for example 5.80 against 5.07 for the table gate on Cramped
Corridor at cost 0.10. The largest gaps are on Cramped Corridor, where the
linear gate sends 3.58 messages per episode at cost 0.25 and its random gate
4.58. Where the random gate sends more, it also pays for more messages, so
part of the learned gate's lead there comes from sending less. On
Coordination Ring (table gate, costs 0 and 0.50) and on Cramped Corridor at
cost 0.50 the random gate sends less instead. On Asymmetric
Advantages the table gate sends exactly 3 messages on every seed and the
random gate 3.34.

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
[learned-results.json](results/learned-results.json) hold the same comparisons for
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
[learned-results.json](results/learned-results.json) holds both statistics and every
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
[`diagnostics.py`](experiments/diagnostics.py) measures this on the 500 held-out seeds
([diagnostics-results.json](results/diagnostics-results.json)):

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

[`controller_variants.py`](experiments/controller_variants.py) reruns silent,
always-send and the heuristic on the held-out seeds under each combination
([controller-variants-results.json](results/controller-variants-results.json)). It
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

## Messages that address blocked moves (exploratory)

In every result above, a message can only change which task the receiver
picks. It never changes how the receiver walks, so it cannot prevent two
agents from blocking each other on the way to different targets. The
`Controller` option `route_around` (default off) adds that: a receiver that
keeps its task after a message steps off the tiles on the sender's
announced path, when a detour at most `ROUTE_AROUND_SLACK` (2) steps longer
exists. Task choice is unchanged.

[`route_around.py`](experiments/route_around.py) reruns silent, always-send and the
heuristic on the 500 held-out seeds with the option off and on
([route-around-results.json](results/route-around-results.json)). Silent sends no
messages, so its episodes are identical either way, which the script
checks. It does not refit the learned gates. Option on minus option off, IQM
per episode with paired bootstrap 95% intervals:

| Layout | Always send: blocked moves | Always send: team reward | Heuristic: blocked moves | Heuristic: team reward |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | +7.98 (+6.88 to +9.11) | −2.40 (−4.32 to −0.56) | −0.03 (−0.10 to +0.00) | −0.08 (−0.24 to +0.00) |
| Coordination Ring | −46.21 (−51.46 to −41.21) | +9.44 (+6.40 to +12.72) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| Forced Coordination | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| Asymmetric Advantages | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| Cramped Corridor | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |

On Coordination Ring, routing around the announced path cuts always-send's
blocked moves from 191.77 to 145.56 and raises its IQM team reward from
150.80 to 160.24, 18.32 above silent. So messages can prevent physical
obstruction there, which supports the proposal's claim. The heuristic gets
none of this benefit, because it only sends when the receiver's task choice
could change, and those are not the ticks when paths cross. On Cramped Room
detours add blocked moves and cost reward, and on the other three layouts
the option made no difference. A gate that sends when paths are about to
cross would be the natural follow-up.

## Primary comparison

The README reports many paired intervals, so a few exclude zero by chance.
We therefore name one family of primary tests: for each learned gate,
layout and message cost, the learned gate's IQM adjusted reward minus that
of its matched random gate. Both send about the same number of messages at
the same eligible conflicts, so a positive difference means the gate picks
better moments to send, not just a better amount.
[`primary.py`](experiments/primary.py) computes two-sided paired bootstrap p-values
(10,000 resamples) and Holm-corrects them across the whole family
(`python experiments/primary.py --markdown`). The intervals are the ones in the
comparisons above. Every other comparison in this README is exploratory.

| Gate | Layout | Cost | Gate − matched random | 95% interval | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Table | Cramped Room | 0.00 | +2.09 | +0.49 to +3.62 | 0.170 |
| Table | Cramped Room | 0.10 | +2.93 | +1.20 to +4.53 | 0.009 ✓ |
| Table | Cramped Room | 0.25 | +3.56 | +1.82 to +5.30 | 0.008 ✓ |
| Table | Cramped Room | 0.50 | +2.92 | +1.19 to +4.53 | 0.009 ✓ |
| Table | Coordination Ring | 0.00 | +3.33 | +1.52 to +5.11 | 0.009 ✓ |
| Table | Coordination Ring | 0.10 | +3.72 | +1.90 to +5.56 | 0.008 ✓ |
| Table | Coordination Ring | 0.25 | +4.81 | +2.94 to +6.63 | 0.008 ✓ |
| Table | Coordination Ring | 0.50 | +4.69 | +2.85 to +6.56 | 0.008 ✓ |
| Table | Forced Coordination | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Forced Coordination | 0.10 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Forced Coordination | 0.25 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Forced Coordination | 0.50 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Asymmetric Advantages | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Asymmetric Advantages | 0.10 | +0.03 | +0.03 to +0.04 | 0.008 ✓ |
| Table | Asymmetric Advantages | 0.25 | +0.08 | +0.07 to +0.10 | 0.008 ✓ |
| Table | Asymmetric Advantages | 0.50 | +0.17 | +0.14 to +0.20 | 0.008 ✓ |
| Table | Cramped Corridor | 0.00 | +6.99 | +3.18 to +9.10 | 0.008 ✓ |
| Table | Cramped Corridor | 0.10 | +6.99 | +3.29 to +9.13 | 0.008 ✓ |
| Table | Cramped Corridor | 0.25 | +5.00 | +1.41 to +7.45 | 0.151 |
| Table | Cramped Corridor | 0.50 | +2.76 | -0.86 to +5.42 | 1.000 |
| Linear | Cramped Room | 0.00 | +0.68 | -0.08 to +1.50 | 1.000 |
| Linear | Cramped Room | 0.10 | +1.50 | +0.14 to +2.87 | 0.477 |
| Linear | Cramped Room | 0.25 | +3.16 | +1.37 to +4.89 | 0.019 ✓ |
| Linear | Cramped Room | 0.50 | +4.41 | +2.75 to +6.10 | 0.008 ✓ |
| Linear | Coordination Ring | 0.00 | +3.51 | +1.97 to +5.09 | 0.008 ✓ |
| Linear | Coordination Ring | 0.10 | +4.42 | +2.90 to +6.09 | 0.008 ✓ |
| Linear | Coordination Ring | 0.25 | +7.64 | +5.84 to +9.59 | 0.008 ✓ |
| Linear | Coordination Ring | 0.50 | +5.61 | +3.85 to +7.54 | 0.008 ✓ |
| Linear | Forced Coordination | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Forced Coordination | 0.10 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Forced Coordination | 0.25 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Forced Coordination | 0.50 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.10 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.25 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.50 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Cramped Corridor | 0.00 | +11.03 | +8.54 to +13.45 | 0.008 ✓ |
| Linear | Cramped Corridor | 0.10 | +9.02 | +6.61 to +10.94 | 0.008 ✓ |
| Linear | Cramped Corridor | 0.25 | +7.09 | +5.17 to +8.87 | 0.008 ✓ |
| Linear | Cramped Corridor | 0.50 | +5.55 | +3.80 to +7.24 | 0.008 ✓ |

✓ marks a Holm-corrected p-value below 0.05 across all 40 tests. The table
gate passes on Cramped Room from cost 0.10, on Coordination Ring at every
cost, and on Cramped Corridor at costs 0 and 0.10. The linear gate passes on
Coordination Ring and Cramped Corridor at every cost and on Cramped Room
from cost 0.25. Forced Coordination is 0 throughout because neither gate
ever has an eligible conflict there. On Asymmetric Advantages the linear
gate and its random gate both send nothing, and the table gate's small
passing differences (+0.03 to +0.17) come from sending 0.34 fewer messages
per episode than its random gate, not from better timing.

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

There are two viewers. Both run from the repo root and serve http://127.0.0.1:8000, so run
one at a time or pass `--port`.

### 3D viewer (`visualization/`)

```sh
./visualization_start.sh                      # same as: .venv/bin/python -m visualization.live (args pass through)
.venv/bin/python -m visualization.visualize   # offline: records episodes into results/replay.html
```

The live viewer steps the simulator in Python and streams it to the page. It shows two
gates side by side on the same seed, so any difference comes from communication alone. You
can switch layout, gates and seed (each change restarts the episode), set play/pause/step
and speed, and scrub back through steps already played. The gates are **never**,
**always**, **heuristic** and, when trained gates are present in `results/gates/` (not
tracked by git), **learned** at each training cost. The **learned (live c)** gate uses the
gate trained at c=0 and speaks when Q(speak) − Q(silent) > c, so dragging the cost slider
shows the agents talking more or less in real time. Without trained gates the viewer offers
never/always/heuristic only. Stop the server with Ctrl+C.

The kitchens are drawn with three.js (r170, vendored in `visualization/static/` and inlined
into both pages, so they work offline). **3D / Top** switches between an isometric and a
top-down camera. When a chef messages its teammate, a speech bubble shows the announced
task, and its announced route stays on the floor as a dotted line ending in a pin. The route
stays visible while the chef keeps to it, which is the same rule the teammate uses to keep
trusting the message. The gate training code that produced `results/gates/` is in git
history, under `Code/cacl/train_gate.py`.

### Experiment viewer (`experiments/viewer.py`)

```sh
.venv/bin/python experiments/viewer.py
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

Experiment code is in `experiments/`, the 3D viewer package in `visualization/`, tests in `tests/` (run them all with `.venv/bin/python -m pytest`), and saved results in `results/`.

| File | What it does |
| --- | --- |
| [`pilot.py`](experiments/pilot.py) | Scripted controller (including counter handoffs), the silent, always-send and heuristic gates, and the episode loop. Runs the silent vs always-send pilot. |
| [`learned.py`](experiments/learned.py) | Paired replay and the finite-horizon Q fit for the learned gate. |
| [`experiments.py`](experiments/experiments.py) | Random baselines and their calibration, IQM and bootstrap statistics, the heuristic and cost-sweep experiments, and the learned gate's checks. |
| [`diagnostics.py`](experiments/diagnostics.py) | Counts agent decisions frozen holding a dish or an onion, and deliveries by agent, for silent and the heuristic. |
| [`controller_variants.py`](experiments/controller_variants.py) | Reruns the baselines with each combination of the `set_down` and `fetch_limit` controller options. |
| [`route_around.py`](experiments/route_around.py) | Reruns the baselines with the `route_around` controller option off and on. |
| [`primary.py`](experiments/primary.py) | The primary test: each learned gate against its matched random gate, Holm-corrected. |
| [`metrics.py`](experiments/metrics.py) | Orders completed by condition and cost, paired differences, win/tie/loss, and the orders-against-messages figure. |
| [`plots.py`](experiments/plots.py) | Draws the cost-sweep, blocked-move, duplicate-commitment and message figures from `learned-results.json`. |
| [`test_learned.py`](tests/test_learned.py) | Unit tests for the Q targets, the eligibility rules, budget matching, the statistics, the primary test and `route_around`. |
| [`viewer.py`](experiments/viewer.py) | Local web page that plays two send policies side by side, with tunable cost and seed. |
| [`test_viewer.py`](tests/test_viewer.py) | Tests that the viewer's per-tick frames match the episode metrics. |
| [`visualization_start.sh`](visualization_start.sh) | Starts the 3D live viewer. |
| [`visualization/live.py`](visualization/live.py) | 3D live viewer: local server, simulator thread, server-sent event stream. |
| [`visualization/visualize.py`](visualization/visualize.py) | Frame capture and page assembly (inlines `visualization/static/`); writes the offline replay `results/replay.html`. |
| [`visualization/static/`](visualization/static/) | Viewer page style (`viewer.css`), three.js board (`board.js`) and vendored three.js. |
| `visualization/team.py`, `tasks.py`, `planner.py`, `features.py`, `env_wrapper.py`, `kitchen.py` | The agents the 3D viewer runs: sequential communication loop, scripted tasks, space-time A* around the teammate's announced path, gate features, simulator wrapper and static layout facts. |
| [`visualization/gates.py`](visualization/gates.py) | Never, always, heuristic and learned (linear Q) gates for the 3D viewer, and where trained gates are saved. |
| [`test_live.py`](tests/test_live.py) | Tests the 3D viewer's frame capture and live server. |

## Run it locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The simulator revision is
pinned in [`requirements.txt`](requirements.txt).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python experiments/pilot.py --output /tmp/overcooked-pilot.json
cmp results/pilot-results.json /tmp/overcooked-pilot.json
.venv/bin/python experiments/experiments.py heuristic --output /tmp/overcooked-heuristic.json
cmp results/heuristic-results.json /tmp/overcooked-heuristic.json
.venv/bin/python experiments/experiments.py learned --workers 2 --output /tmp/overcooked-learned.json
cmp results/learned-results.json /tmp/overcooked-learned.json
.venv/bin/python experiments/plots.py --results results/learned-results.json --output figures/cost-sweep.png
.venv/bin/python experiments/primary.py --markdown
.venv/bin/python experiments/metrics.py --markdown
.venv/bin/python experiments/diagnostics.py --output /tmp/overcooked-diagnostics.json
cmp results/diagnostics-results.json /tmp/overcooked-diagnostics.json
.venv/bin/python experiments/controller_variants.py --output /tmp/overcooked-variants.json
cmp results/controller-variants-results.json /tmp/overcooked-variants.json
.venv/bin/python experiments/route_around.py --workers 2 --output /tmp/overcooked-route-around.json
cmp results/route-around-results.json /tmp/overcooked-route-around.json
```

The learned sweep takes about 77 minutes with `--workers 2`, one layout per
process. The worker count does not change the results. The variants
comparison takes about 25 minutes, the route-around comparison about 4
minutes with `--workers 2`, the primary test about 2 minutes, and the rest a
few minutes each.

[`pilot-results.json`](results/pilot-results.json) contains both conditions' metrics
for each seed and one controlled trace per map.

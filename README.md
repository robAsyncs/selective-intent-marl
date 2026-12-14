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
(teammate distance and path crossings), matches or beats the heuristic in
adjusted reward at every cost on every layout (see [Linear gate](#linear-gate)).

After the check-in we built custom kitchens, a watching receiver with
limited observation, a 2v2 eavesdropping kitchen, and learned gates refit on
each. [FINDINGS.md](FINDINGS.md) summarizes what they show, organized by
the check-in feedback; the sections below have the full results.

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
conflict opportunities. We measured its message count at each
per-opportunity probability on seeds 100–199 and chose the probability that
gives the learned gate's mean message count on the held-out seeds at each
cost. Only that count comes from the held-out seeds, never a reward (see
[Checks](#checks)).

### Linear gate

The table above can only use what fits in a small lookup: the task, capped
distance and lead. The proposal also called for the teammate's distance and
whether the two agents' paths cross, and for approximate Q-learning with
learned weights. The linear gate (`fit_linear_send_policy` in
[`learned.py`](learned.py)) does both. At each eligible conflict it describes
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
what the agents did, so [`metrics.py`](metrics.py) reports them as the
outcome measure ([orders-results.json](orders-results.json)). Orders are whole
numbers and most episodes tie, so these are means over the 500 held-out
seeds, with paired bootstrap 95% intervals.

![Orders completed against messages sent, by layout](figures/orders-vs-messages.png)

Each filled point is a fixed gate. Each solid line is a learned gate across
the four message costs, and the dashed line in the same color is its matched
random gate. Up and to the left is better: more orders from fewer messages.

The linear gate in orders per episode:

| Layout | Cost | Linear − silent | Linear − heuristic | Linear − matched random | Linear vs silent: wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | +0.16 (+0.09 to +0.23) | +0.01 (−0.00 to +0.03) | +0.03 (−0.00 to +0.06) | 155 / 256 / 89 |
| Cramped Room | 0.10 | +0.16 (+0.09 to +0.23) | +0.01 (−0.02 to +0.03) | +0.04 (+0.01 to +0.09) | 150 / 262 / 88 |
| Cramped Room | 0.25 | +0.11 (+0.04 to +0.18) | −0.04 (−0.06 to −0.01) | +0.06 (+0.00 to +0.11) | 151 / 243 / 106 |
| Cramped Room | 0.50 | +0.15 (+0.08 to +0.22) | +0.00 (−0.02 to +0.03) | +0.15 (+0.09 to +0.21) | 150 / 265 / 85 |
| Coordination Ring | 0.00 | +0.48 (+0.36 to +0.60) | +0.06 (−0.00 to +0.12) | +0.18 (+0.11 to +0.25) | 239 / 149 / 112 |
| Coordination Ring | 0.10 | +0.46 (+0.34 to +0.59) | +0.04 (−0.02 to +0.11) | +0.22 (+0.14 to +0.30) | 238 / 143 / 119 |
| Coordination Ring | 0.25 | +0.46 (+0.35 to +0.59) | +0.05 (−0.03 to +0.12) | +0.36 (+0.27 to +0.45) | 229 / 149 / 122 |
| Coordination Ring | 0.50 | +0.29 (+0.19 to +0.39) | −0.13 (−0.24 to −0.02) | +0.26 (+0.17 to +0.35) | 171 / 236 / 93 |
| Asymmetric Advantages | 0.00 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Asymmetric Advantages | 0.10 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Asymmetric Advantages | 0.25 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Asymmetric Advantages | 0.50 | +0.00 (+0.00 to +0.00) | +1.00 (+1.00 to +1.00) | +0.00 (+0.00 to +0.00) | 0 / 500 / 0 |
| Cramped Corridor | 0.00 | +0.03 (+0.00 to +0.06) | +0.27 (+0.17 to +0.37) | +0.12 (+0.08 to +0.16) | 31 / 452 / 17 |
| Cramped Corridor | 0.10 | +0.03 (+0.00 to +0.05) | +0.27 (+0.17 to +0.36) | +0.08 (+0.05 to +0.11) | 22 / 468 / 10 |
| Cramped Corridor | 0.25 | +0.02 (+0.01 to +0.04) | +0.26 (+0.16 to +0.36) | +0.05 (+0.02 to +0.07) | 13 / 483 / 4 |
| Cramped Corridor | 0.50 | +0.03 (+0.01 to +0.05) | +0.27 (+0.17 to +0.37) | +0.05 (+0.03 to +0.07) | 16 / 480 / 4 |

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
  Ring (+0.18 to +0.36) and Cramped Corridor, and from cost 0.10 on Cramped
  Room (narrowly at 0.10 and 0.25, where the intervals start at +0.01 and
  +0.00).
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
| Cramped Room | 0.00 | +4.88 (+2.64 to +7.04) | −0.24 (−0.96 to +0.48) | +2.12 (+0.56 to +3.65) | +5.12 (+2.88 to +7.28) |
| Cramped Room | 0.10 | +3.93 (+1.73 to +6.09) | +2.64 (+1.03 to +4.25) | +3.09 (+1.37 to +4.74) | +1.29 (−1.13 to +3.59) |
| Cramped Room | 0.25 | +2.35 (+0.15 to +4.53) | +6.81 (+4.60 to +8.89) | +3.52 (+1.77 to +5.26) | −4.46 (−7.11 to −1.91) |
| Cramped Room | 0.50 | +1.49 (−0.51 to +3.34) | +15.54 (+12.62 to +18.40) | +2.90 (+1.16 to +4.50) | −14.05 (−17.17 to −11.05) |
| Coordination Ring | 0.00 | +6.16 (+3.44 to +9.12) | −2.72 (−4.40 to −1.04) | +3.19 (+1.38 to +4.95) | +8.88 (+6.00 to +11.92) |
| Coordination Ring | 0.10 | +4.96 (+2.16 to +7.98) | −1.05 (−2.84 to +0.79) | +3.56 (+1.73 to +5.45) | +6.01 (+3.08 to +9.00) |
| Coordination Ring | 0.25 | +4.29 (+1.54 to +7.42) | +2.59 (+0.69 to +4.41) | +4.51 (+2.70 to +6.28) | +1.70 (−1.22 to +4.70) |
| Coordination Ring | 0.50 | +2.89 (+0.25 to +5.80) | +8.36 (+6.37 to +10.40) | +4.79 (+2.96 to +6.61) | −5.48 (−8.35 to −2.44) |
| Asymmetric Advantages | 0.00 | +0.00 (+0.00 to +0.00) | +20.00 (+20.00 to +20.00) | +0.00 (+0.00 to +0.00) | −20.00 (−20.00 to −20.00) |
| Asymmetric Advantages | 0.10 | −0.30 (−0.30 to −0.30) | +32.15 (+32.09 to +32.21) | −0.00 (−0.01 to +0.01) | −32.45 (−32.51 to −32.39) |
| Asymmetric Advantages | 0.25 | −0.75 (−0.75 to −0.75) | +50.38 (+50.24 to +50.53) | −0.00 (−0.02 to +0.01) | −51.12 (−51.28 to −50.99) |
| Asymmetric Advantages | 0.50 | −1.50 (−1.50 to −1.50) | +80.75 (+80.47 to +81.06) | −0.00 (−0.03 to +0.03) | −82.25 (−82.56 to −81.97) |
| Cramped Corridor | 0.00 | −1.26 (−4.54 to +1.01) | +15.12 (+8.32 to +20.16) | +7.09 (+3.28 to +9.13) | −16.38 (−20.92 to −10.08) |
| Cramped Corridor | 0.10 | −1.81 (−5.07 to +0.69) | +17.23 (+10.66 to +22.36) | +5.91 (+2.14 to +8.00) | −19.04 (−23.58 to −12.70) |
| Cramped Corridor | 0.25 | −3.23 (−6.46 to −0.85) | +19.80 (+13.05 to +25.36) | +4.61 (+0.88 to +7.07) | −23.03 (−27.58 to −16.66) |
| Cramped Corridor | 0.50 | −4.95 (−8.09 to −1.89) | +24.74 (+18.01 to +30.39) | +3.45 (−0.25 to +6.14) | −29.68 (−34.23 to −23.31) |

"Random" is the random gate with the learned gate's eligibility rules,
calibrated to its message budget at each cost.
On Forced Coordination every one of these differences is exactly 0.00
(0.00 to 0.00) at every cost, so those rows are left out.

On both original layouts, the learned gate beat its matched random gate at
every cost: by +2.12 to +3.52 on Cramped Room and +3.19 to +4.79 on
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

The same differences for the linear gate. "Random" is now the random gate
matched to the linear gate's budget, and the last column compares the two
learned gates:

| Layout | Cost | Linear − silent | Linear − heuristic | Linear − random | Linear − table |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | +5.20 (+2.96 to +7.36) | +0.08 (−0.24 to +0.40) | +0.93 (+0.10 to +1.86) | +0.32 (−0.40 to +1.04) |
| Cramped Room | 0.10 | +2.69 (+0.34 to +5.02) | +1.41 (+0.92 to +1.86) | +1.48 (+0.09 to +2.88) | −1.24 (−2.77 to +0.35) |
| Cramped Room | 0.25 | +2.04 (−0.37 to +4.34) | +6.50 (+5.77 to +7.19) | +3.09 (+1.28 to +4.86) | −0.31 (−2.22 to +1.67) |
| Cramped Room | 0.50 | +2.01 (−0.13 to +4.14) | +16.05 (+14.60 to +17.61) | +4.45 (+2.79 to +6.12) | +0.51 (−1.50 to +2.56) |
| Coordination Ring | 0.00 | +8.96 (+6.16 to +12.00) | +0.08 (−1.20 to +1.44) | +3.16 (+1.65 to +4.72) | +2.80 (+1.12 to +4.48) |
| Coordination Ring | 0.10 | +7.45 (+4.72 to +10.47) | +1.44 (+0.16 to +2.79) | +4.12 (+2.59 to +5.71) | +2.50 (+0.64 to +4.34) |
| Coordination Ring | 0.25 | +7.44 (+4.70 to +10.37) | +5.73 (+4.25 to +7.30) | +7.49 (+5.67 to +9.44) | +3.14 (+1.24 to +5.11) |
| Coordination Ring | 0.50 | +4.16 (+1.71 to +6.82) | +9.64 (+7.52 to +11.64) | +5.54 (+3.77 to +7.45) | +1.27 (−0.96 to +3.47) |
| Asymmetric Advantages | 0.00 | +0.00 (+0.00 to +0.00) | +20.00 (+20.00 to +20.00) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| Asymmetric Advantages | 0.10 | +0.00 (+0.00 to +0.00) | +32.45 (+32.39 to +32.51) | +0.00 (+0.00 to +0.00) | +0.30 (+0.30 to +0.30) |
| Asymmetric Advantages | 0.25 | +0.00 (+0.00 to +0.00) | +51.12 (+50.99 to +51.28) | +0.00 (+0.00 to +0.00) | +0.75 (+0.75 to +0.75) |
| Asymmetric Advantages | 0.50 | +0.00 (+0.00 to +0.00) | +82.25 (+81.97 to +82.56) | +0.00 (+0.00 to +0.00) | +1.50 (+1.50 to +1.50) |
| Cramped Corridor | 0.00 | +0.00 (+0.00 to +3.02) | +16.38 (+10.58 to +21.42) | +10.52 (+7.97 to +12.76) | +1.26 (+0.00 to +5.80) |
| Cramped Corridor | 0.10 | −0.49 (−0.57 to +2.18) | +18.55 (+12.80 to +23.56) | +7.95 (+5.70 to +9.97) | +1.32 (−0.04 to +5.53) |
| Cramped Corridor | 0.25 | −0.71 (−0.86 to +1.52) | +22.32 (+16.67 to +27.29) | +5.50 (+3.71 to +7.15) | +2.52 (+0.43 to +6.45) |
| Cramped Corridor | 0.50 | −0.61 (−0.89 to +1.78) | +29.07 (+23.50 to +34.08) | +4.89 (+3.35 to +6.51) | +4.33 (+1.56 to +8.25) |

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
Coordination Ring, Cramped Corridor and Cramped Room, narrowly at cost 0 on
Cramped Room (+0.93, +0.10 to +1.86).
Against silence it gains +4.16 to +8.96 on Coordination Ring and is within
about 1 of silence on Cramped Corridor, the layout where sending hurts.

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

| Layout | Gate | Cost 0: gate − heuristic | Passes | Message gap at 0 / 0.10 / 0.25 / 0.50 | Passes |
| --- | --- | ---: | --- | --- | --- |
| Cramped Room | Table | −0.24 (−0.96 to +0.48) | no | 0.2% / 0.7% / 0.4% / 1.9% | yes |
| Cramped Room | Linear | +0.08 (−0.24 to +0.40) | yes | 1.5% / 1.9% / 1.3% / 2.1% | yes |
| Coordination Ring | Table | −2.72 (−4.40 to −1.04) | no | 1.6% / 2.9% / 1.9% / 0.2% | yes |
| Coordination Ring | Linear | +0.08 (−1.20 to +1.44) | yes | 2.2% / 3.9% / 2.3% / 1.6% | yes |
| Forced Coordination | Table | +0.00 (+0.00 to +0.00) | yes | 0.0% / 0.0% / 0.0% / 0.0% | yes |
| Forced Coordination | Linear | +0.00 (+0.00 to +0.00) | yes | 0.0% / 0.0% / 0.0% / 0.0% | yes |
| Asymmetric Advantages | Table | +20.00 (+20.00 to +20.00) | yes | 0.2% / 0.2% / 0.2% / 0.2% | yes |
| Asymmetric Advantages | Linear | +20.00 (+20.00 to +20.00) | yes | 0.0% / 0.0% / 0.0% / 0.0% | yes |
| Cramped Corridor | Table | +15.12 (+8.32 to +20.16) | yes | 1.2% / 1.6% / 1.4% / 0.2% | yes |
| Cramped Corridor | Linear | +16.38 (+10.58 to +21.42) | yes | 0.4% / 0.8% / 0.7% / 0.3% | yes |

Both checks are run for each learned gate.

The table gate fails the cost-0 check on Coordination Ring, where it trails
the heuristic by 2.72 with an interval that excludes zero, and on Cramped
Room, where it trails by 0.24 within noise. On Coordination Ring it sends
9.94 messages per episode at cost 0 against the heuristic's 27.84, so it
still stays silent at some conflicts where a free message would help. The
linear gate passes the cost-0 check on every layout.

The budget check passes for both learned gates on every layout and cost:
on the held-out seeds each matched random gate sends within 5% of its
learned gate's messages. The random gate's rate is measured on the
calibration seeds, and its target is the learned gate's mean messages on
the held-out seeds; only that count is taken from the held-out seeds, never
a reward. An earlier version matched the learned gate's count on the
calibration seeds instead. A learned gate's own count differs between the
two seed sets (for example 5.80 against 5.07 for the table gate on Cramped
Corridor at cost 0.10), and the bisection's 1/256 rate steps were too coarse
at low counts, so the check failed on four layouts with gaps up to 28%.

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
| Cramped Room | 0.00 | −5.94 (−7.02 to −4.92) | +3.86 (+3.10 to +4.61) | −2.20 (−3.01 to −1.42) |
| Cramped Room | 0.10 | −4.83 (−5.90 to −3.81) | +4.97 (+3.96 to +5.87) | −1.66 (−2.46 to −0.88) |
| Cramped Room | 0.25 | −3.29 (−4.20 to −2.38) | +6.51 (+5.42 to +7.58) | −0.85 (−1.56 to −0.17) |
| Cramped Room | 0.50 | −1.17 (−2.00 to −0.34) | +8.63 (+7.44 to +9.87) | −0.44 (−1.17 to +0.31) |
| Coordination Ring | 0.00 | +8.34 (+3.38 to +13.47) | +0.86 (−3.10 to +4.84) | +5.25 (+1.87 to +8.97) |
| Coordination Ring | 0.10 | +6.94 (+1.99 to +12.03) | −0.55 (−4.84 to +3.60) | +4.48 (+1.10 to +8.13) |
| Coordination Ring | 0.25 | +5.42 (+0.32 to +10.30) | −2.07 (−6.68 to +2.00) | +2.96 (−0.66 to +6.51) |
| Coordination Ring | 0.50 | +6.15 (+1.31 to +10.99) | −1.34 (−5.98 to +3.04) | +4.80 (+0.74 to +8.61) |

Duplicate commitments:

| Layout | Cost | Learned − silent | Learned − heuristic | Learned − random |
| --- | ---: | ---: | ---: | ---: |
| Cramped Room | 0.00 | −6.98 (−11.82 to −1.96) | +4.48 (+3.38 to +5.71) | −2.88 (−5.96 to +0.56) |
| Cramped Room | 0.10 | −8.82 (−13.25 to −4.36) | +2.64 (+0.19 to +5.04) | −6.06 (−9.05 to −3.01) |
| Cramped Room | 0.25 | −5.71 (−10.13 to −1.25) | +5.75 (+2.48 to +8.92) | −4.37 (−7.62 to −1.39) |
| Cramped Room | 0.50 | −1.17 (−5.62 to +3.16) | +10.29 (+6.22 to +14.52) | −1.43 (−5.11 to +2.44) |
| Coordination Ring | 0.00 | −7.02 (−7.87 to −6.22) | +6.92 (+6.32 to +7.47) | −2.47 (−3.08 to −1.92) |
| Coordination Ring | 0.10 | −5.99 (−6.84 to −5.17) | +7.95 (+7.29 to +8.64) | −2.49 (−3.16 to −1.86) |
| Coordination Ring | 0.25 | −5.25 (−6.12 to −4.40) | +8.69 (+8.00 to +9.39) | −2.45 (−3.14 to −1.77) |
| Coordination Ring | 0.50 | −4.60 (−5.42 to −3.74) | +9.34 (+8.62 to +10.08) | −2.89 (−3.62 to −2.15) |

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
on Coordination Ring at every cost (−2.45 to −2.89) and on Cramped Room at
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
(within 0.03), so there it learned to send less, not which conflicts to
message. On Cramped Corridor it beat the matched random gate by 4.61 to 7.09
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

## Messages that address blocked moves (exploratory)

In every result above, a message can only change which task the receiver
picks. It never changes how the receiver walks, so it cannot prevent two
agents from blocking each other on the way to different targets. The
`Controller` option `route_around` (default off) adds that: a receiver that
keeps its task after a message steps off the tiles on the sender's
announced path, when a detour at most `ROUTE_AROUND_SLACK` (2) steps longer
exists. Task choice is unchanged.

[`route_around.py`](route_around.py) reruns silent, always-send and the
heuristic on the 500 held-out seeds with the option off and on
([route-around-results.json](route-around-results.json)). Silent sends no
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
[`primary.py`](primary.py) computes two-sided paired bootstrap p-values
(10,000 resamples) and Holm-corrects them across the whole family
(`python primary.py --markdown`). The intervals are the ones in the
comparisons above. Every other comparison in this README is exploratory.

| Gate | Layout | Cost | Gate − matched random | 95% interval | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Table | Cramped Room | 0.00 | +2.12 | +0.56 to +3.65 | 0.189 |
| Table | Cramped Room | 0.10 | +3.09 | +1.37 to +4.74 | 0.008 ✓ |
| Table | Cramped Room | 0.25 | +3.52 | +1.77 to +5.26 | 0.008 ✓ |
| Table | Cramped Room | 0.50 | +2.90 | +1.16 to +4.50 | 0.010 ✓ |
| Table | Coordination Ring | 0.00 | +3.19 | +1.38 to +4.95 | 0.014 ✓ |
| Table | Coordination Ring | 0.10 | +3.56 | +1.73 to +5.45 | 0.008 ✓ |
| Table | Coordination Ring | 0.25 | +4.51 | +2.70 to +6.28 | 0.008 ✓ |
| Table | Coordination Ring | 0.50 | +4.79 | +2.96 to +6.61 | 0.008 ✓ |
| Table | Forced Coordination | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Forced Coordination | 0.10 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Forced Coordination | 0.25 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Forced Coordination | 0.50 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Asymmetric Advantages | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Table | Asymmetric Advantages | 0.10 | -0.00 | -0.01 to +0.01 | 1.000 |
| Table | Asymmetric Advantages | 0.25 | -0.00 | -0.02 to +0.01 | 1.000 |
| Table | Asymmetric Advantages | 0.50 | -0.00 | -0.03 to +0.03 | 1.000 |
| Table | Cramped Corridor | 0.00 | +7.09 | +3.28 to +9.13 | 0.008 ✓ |
| Table | Cramped Corridor | 0.10 | +5.91 | +2.14 to +8.00 | 0.032 ✓ |
| Table | Cramped Corridor | 0.25 | +4.61 | +0.88 to +7.07 | 0.312 |
| Table | Cramped Corridor | 0.50 | +3.45 | -0.25 to +6.14 | 1.000 |
| Linear | Cramped Room | 0.00 | +0.93 | +0.10 to +1.86 | 0.803 |
| Linear | Cramped Room | 0.10 | +1.48 | +0.09 to +2.88 | 0.673 |
| Linear | Cramped Room | 0.25 | +3.09 | +1.28 to +4.86 | 0.035 ✓ |
| Linear | Cramped Room | 0.50 | +4.45 | +2.79 to +6.12 | 0.008 ✓ |
| Linear | Coordination Ring | 0.00 | +3.16 | +1.65 to +4.72 | 0.008 ✓ |
| Linear | Coordination Ring | 0.10 | +4.12 | +2.59 to +5.71 | 0.008 ✓ |
| Linear | Coordination Ring | 0.25 | +7.49 | +5.67 to +9.44 | 0.008 ✓ |
| Linear | Coordination Ring | 0.50 | +5.54 | +3.77 to +7.45 | 0.008 ✓ |
| Linear | Forced Coordination | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Forced Coordination | 0.10 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Forced Coordination | 0.25 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Forced Coordination | 0.50 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.00 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.10 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.25 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Asymmetric Advantages | 0.50 | +0.00 | +0.00 to +0.00 | 1.000 |
| Linear | Cramped Corridor | 0.00 | +10.52 | +7.97 to +12.76 | 0.008 ✓ |
| Linear | Cramped Corridor | 0.10 | +7.95 | +5.70 to +9.97 | 0.008 ✓ |
| Linear | Cramped Corridor | 0.25 | +5.50 | +3.71 to +7.15 | 0.008 ✓ |
| Linear | Cramped Corridor | 0.50 | +4.89 | +3.35 to +6.51 | 0.008 ✓ |

✓ marks a Holm-corrected p-value below 0.05 across all 40 tests. The table
gate passes on Cramped Room from cost 0.10, on Coordination Ring at every
cost, and on Cramped Corridor at costs 0 and 0.10. The linear gate passes on
Coordination Ring and Cramped Corridor at every cost and on Cramped Room
from cost 0.25. Forced Coordination is 0 throughout because neither gate
ever has an eligible conflict there. On Asymmetric Advantages the linear
gate and its random gate both send nothing, and the table gate is within
noise of its random gate (−0.00 at every cost). An earlier version passed
there with small differences (+0.03 to +0.17); those came from its random
gate sending 0.34 more messages per episode, and they went away once the
random gate was matched to the gate's held-out message count.

### Primary tests for the new designs

The designs built after the check-in get the same treatment, one family
each, Holm-corrected within the family (`python primary.py --design all`,
saved in [`primary-results.json`](primary-results.json)). Their claims are
about completed orders, the measure no gate is rewarded on directly, so
each test is the paired IQM difference in completed orders (team A's own
orders in 2v2) between a fitted gate, gate D or Gate E, and its own matched
random gate, at every setting and cost. Each family asks its own question,
so the corrections are not pooled across designs.

| Design | Tests | Interval excludes zero | Holm p < 0.05 |
| --- | ---: | ---: | ---: |
| Custom kitchens (two recipes, one-recipe control) | 32 | 23 | 19 |
| Observation levels (gate D with visibility features, Gate E) | 64 | 33 | 24 |
| Gate D with a recipe feature | 32 | 21 | 19 |
| 2v2, one decision per announcement | 32 | 13 | 1 |
| 2v2, one decision per tick | 32 | 5 | 2 |

What survives:

- **Custom kitchens.** Gate D beats its random gate at every cost in the
  one-recipe control, but in the two-recipe kitchen only at costs 1.5 and
  2.0; its smaller leads at 0.25 to 1.0 do not survive. Gate E survives
  at every cost up to 1.0 in the two-recipe kitchen and up to 0.25 in the
  control. From cost 0.50 in the control it sends 2.21 messages or fewer
  and ties its random gate.
- **Observation levels.** With the item hidden, gate D survives at every
  cost. At view range 1 it survives only at costs 1.0 and 1.5, and blind
  only at 1.5 and 2.0. Gate E survives at view range 1 and blind from cost
  0.10 to 1.0, and with the item hidden at 0.10 and 0.25. Its cost-0 leads
  at view range 1 and blind (+0.11 and +0.09) do not. Blind and the
  two-recipe kitchen are the same episodes; the cost-0 lead survives in the
  smaller kitchen family (Holm p 0.022) but not here (0.064), so it is
  borderline.
- **Recipe gate.** It survives with the item hidden at every cost, at view
  range 1 from cost 0.10, and blind at 0.25 to 0.75 and 2.0.
- **2v2.** Almost nothing survives. Per announcement only Gate E at `p` =
  0.5, cost 0 (+0.37 orders); per tick only Gate E at `p` = 0.25, cost
  0.25 (+0.25, Holm p 0.0498) and `p` = 0.5, cost 0.10 (+0.30). No gate D
  comparison survives in either scope. In 2v2 the learned gates mostly
  learned how much to send, not which messages to send.

## Two-recipe kitchen (go/no-go)

On the bundled layouts, what an agent holds gives away most of its plan: an
agent carrying an onion is heading for a pot. We built a kitchen where the
held item does not say which pot the agent wants
([`layouts/two_recipe.layout`](layouts/two_recipe.layout)):

```
XXXOXXX
X     D
X P P X
X     S
XXXTXXX
```

Onions are at the top and tomatoes at the bottom, the same distance from
both pots. Each pot stands on its own and can be reached from four sides.
The only orders are three onions or three tomatoes, each worth 20, with the
default cook time. Which ingredient an agent fetches depends on where it
stands, so an onion carrier and a tomato carrier can both head for the same
empty pot. If both add on the same tick, the pot holds a mixed soup that no
order accepts, and delivering it pays 0. Each seed draws both agents' start
tiles from the empty floor (`Controller(random_starts=True)`), from a stream
seeded only by the seed, so paired conditions start identically.

In this kitchen (`make_controller("two_recipe")`), the controller also
fetches and adds tomatoes. An agent adds only to a pot that is empty or
holds its own ingredient, and starts a mixed pot at once so the pot is not
blocked for the rest of the episode. Each pot-filling intent names its
ingredient, so two agents adding different ingredients to the same pot
count as a conflict. The heuristic sends when the teammate could reach the
same empty pot with a different ingredient. Other layouts keep the
onion-only controller and their fixed start tiles, so every result above is
unchanged.

Two counts are added for this kitchen. Ruined soups are mixed soups that
start cooking. Wasted ingredients are the ingredients in them. Completed
orders count only deliveries that pay, because the simulator also logs the
0-value delivery of a ruined soup.

**Go/no-go check.** Two conditions must hold under both the default script
and the script with `set_down` and `fetch_limit`. (a) Always-send beats
silence by at least one soup (+20 IQM team reward), with a paired bootstrap
95% interval that excludes zero. (b) A gate that sends every tick only
from tick 10 on keeps at least half of that gain, with an interval that
excludes zero, so the gain does not come from the opening alone. A first
version of this kitchen, with fixed start tiles and onions and tomatoes on
opposite walls, mixed exactly one soup per seed at the opening and failed
(b). We chose this layout from 60 candidates on the calibration seeds
(100–199). Everything below uses the 500 held-out seeds (2000–2499).

| Script | Condition | Team reward IQM (95% interval) | Mean | Orders | Ruined soups | Wasted ingredients | Messages |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | Silent | 245.04 (241.92 to 248.40) | 246.52 | 12.25 | 0.44 | 0.87 | 0.00 |
| Default | Always send | 261.44 (258.40 to 264.32) | 261.40 | 13.07 | 0.00 | 0.00 | 400.00 |
| Default | Heuristic | 261.44 (258.40 to 264.32) | 261.40 | 13.07 | 0.00 | 0.00 | 61.80 |
| Both options | Silent | 251.44 (249.68 to 253.68) | 252.88 | 12.57 | 0.26 | 0.53 | 0.00 |
| Both options | Always send | 280.80 (280.00 to 282.32) | 283.36 | 14.04 | 0.00 | 0.00 | 400.00 |
| Both options | Heuristic | 280.80 (280.00 to 282.32) | 283.36 | 14.04 | 0.00 | 0.00 | 92.85 |

Orders, ruined soups, wasted ingredients and messages are IQMs per episode.
By mean, silence ruins 0.68 soups per episode with the default script and
0.51 with both options. Paired differences from silence in IQM team reward,
with bootstrap 95% intervals:

| Script | Always send | Mean gain | First 10 ticks only | From tick 10 only | Late share | GO |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Default | +16.40 (+12.56 to +19.92) | +14.88 (+11.60 to +18.08) | +3.28 (+0.32 to +6.40) | +13.04 (+9.28 to +16.40) | 80% | no: (a) fails |
| Both options | +29.36 (+26.88 to +31.60) | +30.48 (+27.96 to +32.88) | +3.20 (+0.72 to +5.44) | +28.16 (+25.60 to +30.56) | 96% | yes |

The check says NO-GO. With both options the kitchen passes both conditions.
With the default script, most of the gain now comes after the opening, so
(b) holds, but always-send gains 16.40, less than one soup, so (a) fails. On
the calibration seeds this layout gained +26.4 with the default script; it
was the best of 60 candidates there, so some of that was selection luck.

Mixing now recurs. On seeds 2000–2099, 33 ruined soups started in the first
100 ticks and 20 or 21 in each later 100-tick block with the default script.
Messages also cut duplicate commitments by 39.30 (default) and 61.30 (both
options) per episode. With the default script they did not cut blocked
moves (+1.83, −0.84 to +4.66) and raised the decisions in which an agent
stands holding an ingredient with no task from 130 to 157 per episode on
seeds 2000–2099. A receiver that gives way at an empty pot often has no
other pot that takes its ingredient, and the default script has no way to
put it down. The heuristic matched always-send on every seed again. This go/no-go
run has no learned gates; both are fit on this kitchen in [Communication
benefit in the custom kitchens](#communication-benefit-in-the-custom-kitchens).
See [two-recipe-results.json](two-recipe-results.json) for per-seed metrics
and every paired comparison (`experiments.py two-recipe`).

**Primary script for the custom kitchens.** From here on the two-recipe
kitchen, and its one-recipe control, use the script with `set_down` and
`fetch_limit` (`pilot.PRIMARY_SCRIPT`, the default in `make_controller` for
these kitchens). The original script misses the +20 bar at +16.40 because
an agent that gives way has nowhere to put its ingredient: it stands still
until a pot takes it. With both options it can set the item down, and the
kitchen passes both go/no-go conditions (+29.36, 96% of it from tick 10 on).
The go/no-go table above keeps both scripts. The bundled layouts keep the
original script, so every earlier result is unchanged.

## Communication benefit in the custom kitchens

Does sending help more where a teammate's intent cannot be read from what
it holds? We ran the full cost sweep on the two-recipe kitchen and on a
one-recipe control ([`layouts/one_recipe.layout`](layouts/one_recipe.layout)):
the same geometry, start tiles and primary script, with a second onion crate
in place of the tomatoes and onion orders only, so any carried onion fits
any open pot. Each kitchen has silent, always-send, the heuristic, the
learned gate (gate D, refit at each cost on training seeds 1000–1999) and
its matched random gate, all on held-out seeds 2000–2499. Gate E (the
linear gate, see [Linear gate](#linear-gate)) is fit on the same probes with
its own matched random gate; see [Gate E in the custom
kitchens](#gate-e-in-the-custom-kitchens). Adding it left every gate D number
in the file unchanged. Without Gate E the sweep
(`experiments.py kitchen-sweep --workers 8`) took 21 minutes for eight costs
on 8 processes; with it, 112 minutes on 5 processes while other runs shared
the machine. See [kitchen-sweep-results.json](kitchen-sweep-results.json).

![Benefit of communication over silence against message cost, one-recipe and two-recipe kitchens](figures/kitchen-benefit.png)

Each line is a paired IQM difference in adjusted reward from silence, with
its bootstrap 95% interval shaded. Always-send pays for 400 messages and
leaves the plot by a cost of 0.10. The learned gate's benefit falls faster
with cost in the two-recipe kitchen and stops beating silence from a cost
of 0.75, while in the control it stays above silence at every cost.

IQM adjusted reward per episode:

| Kitchen | Cost | Silent | Always send | Heuristic | Learned | Matched random | Learned messages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One recipe | 0.00 | 272.40 | 302.32 | 302.32 | 304.56 | 288.87 | 23.72 |
| One recipe | 0.10 | 272.40 | 262.32 | 292.69 | 300.39 | 285.35 | 21.38 |
| One recipe | 0.25 | 272.40 | 202.32 | 278.25 | 296.52 | 281.21 | 18.36 |
| One recipe | 0.50 | 272.40 | 102.32 | 254.12 | 291.45 | 275.74 | 13.85 |
| One recipe | 0.75 | 272.40 | 2.32 | 229.91 | 285.12 | 272.21 | 11.88 |
| One recipe | 1.00 | 272.40 | −97.68 | 205.74 | 283.03 | 269.52 | 10.10 |
| One recipe | 1.50 | 272.40 | −297.68 | 157.46 | 279.32 | 265.30 | 8.59 |
| One recipe | 2.00 | 272.40 | −497.68 | 109.45 | 275.71 | 261.89 | 7.89 |
| Two recipes | 0.00 | 251.44 | 280.80 | 280.80 | 270.32 | 271.61 | 31.89 |
| Two recipes | 0.10 | 251.44 | 240.80 | 271.70 | 267.87 | 266.30 | 27.89 |
| Two recipes | 0.25 | 251.44 | 180.80 | 258.06 | 263.58 | 261.41 | 23.96 |
| Two recipes | 0.50 | 251.44 | 80.80 | 235.27 | 257.20 | 254.22 | 19.18 |
| Two recipes | 0.75 | 251.44 | −19.20 | 212.45 | 252.81 | 249.28 | 15.04 |
| Two recipes | 1.00 | 251.44 | −119.20 | 189.68 | 250.86 | 247.33 | 11.14 |
| Two recipes | 1.50 | 251.44 | −319.20 | 143.83 | 249.79 | 244.39 | 7.78 |
| Two recipes | 2.00 | 251.44 | −519.20 | 97.26 | 249.49 | 243.71 | 5.73 |

**Always-send helps about as much in both kitchens:** +29.36 (+26.88 to
+31.60) over silence with two recipes and +29.92 (+26.64 to +33.36) with
one. The heuristic again matched always-send on every seed, with 92.85 and
95.87 messages per episode (IQMs).

**What this gain measures.** The gain is the benefit of any information
about the teammate, not of hidden intent. Silence here is blind: the
controller plans as if the teammate were absent. And the script is shared,
deterministic and nearest-task, so a teammate's intent can be read from the
visible state in both kitchens. A receiver that watches its teammate instead
(`Controller(observe=True)`, see [Hidden intent](#hidden-intent-go-no-go))
predicts that intent with the same public rule and recovers the whole gain
without a message: watching beats blind silence by +29.44 (+26.96 to
+31.68) with two recipes and +30.32 (+27.04 to +33.76) with one, and
always-send adds nothing over watching (−0.08 and −0.40, intervals across
zero). Held-out seeds 2000–2499, from
[hidden-intent-results.json](hidden-intent-results.json) (public-choice
reference). So these kitchens do not test whether hidden intent makes
messages worth more, and the learned-gate results above compare gates on
information a watching agent already has.

**Primary comparison: orders, learned minus its matched random gate.** In the
two-recipe kitchen the learned gate is no better than random sending at
cost 0 (−0.06 orders) and only slightly better at higher costs (+0.08 to
+0.28 by IQM, −0.02 to +0.18 by mean); after the Holm correction only
costs 1.5 and 2.0 survive (see [Primary tests for the new
designs](#primary-tests-for-the-new-designs)). In the one-recipe control it beats
random at every cost by +0.59 to +0.79 orders. Paired differences in
completed orders per episode, IQM with bootstrap 95% intervals, and the
mean difference:

| Kitchen | Cost | Learned − random | Mean | Learned − heuristic | Mean | Learned − silent | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two recipes | 0.00 | −0.06 (−0.15 to +0.03) | −0.10 | −0.52 (−0.63 to −0.42) | −0.71 | +0.94 (+0.81 to +1.06) | +0.81 |
| Two recipes | 0.10 | +0.08 (−0.01 to +0.17) | −0.02 | −0.50 (−0.61 to −0.40) | −0.73 | +0.97 (+0.83 to +1.08) | +0.79 |
| Two recipes | 0.25 | +0.11 (+0.01 to +0.20) | +0.02 | −0.54 (−0.66 to −0.44) | −0.79 | +0.93 (+0.79 to +1.05) | +0.73 |
| Two recipes | 0.50 | +0.17 (+0.03 to +0.31) | +0.06 | −0.65 (−0.81 to −0.50) | −0.90 | +0.82 (+0.65 to +0.98) | +0.62 |
| Two recipes | 0.75 | +0.20 (+0.06 to +0.34) | +0.06 | −0.78 (−0.94 to −0.63) | −1.06 | +0.69 (+0.52 to +0.84) | +0.47 |
| Two recipes | 1.00 | +0.19 (+0.03 to +0.33) | +0.11 | −0.90 (−1.06 to −0.74) | −1.12 | +0.57 (+0.39 to +0.73) | +0.40 |
| Two recipes | 1.50 | +0.24 (+0.11 to +0.39) | +0.14 | −0.96 (−1.11 to −0.80) | −1.20 | +0.51 (+0.34 to +0.68) | +0.32 |
| Two recipes | 2.00 | +0.28 (+0.14 to +0.41) | +0.18 | −0.98 (−1.13 to −0.83) | −1.22 | +0.49 (+0.33 to +0.64) | +0.30 |
| One recipe | 0.00 | +0.78 (+0.64 to +0.93) | +0.62 | +0.11 (−0.08 to +0.30) | +0.03 | +1.61 (+1.43 to +1.78) | +1.62 |
| One recipe | 0.10 | +0.75 (+0.60 to +0.91) | +0.62 | +0.02 (−0.17 to +0.21) | −0.03 | +1.52 (+1.34 to +1.69) | +1.56 |
| One recipe | 0.25 | +0.77 (+0.62 to +0.92) | +0.67 | −0.03 (−0.20 to +0.15) | −0.04 | +1.46 (+1.29 to +1.64) | +1.55 |
| One recipe | 0.50 | +0.79 (+0.63 to +0.96) | +0.77 | −0.17 (−0.38 to +0.03) | −0.10 | +1.33 (+1.15 to +1.51) | +1.49 |
| One recipe | 0.75 | +0.62 (+0.47 to +0.78) | +0.73 | −0.42 (−0.63 to −0.22) | −0.23 | +1.08 (+0.91 to +1.24) | +1.36 |
| One recipe | 1.00 | +0.63 (+0.49 to +0.77) | +0.77 | −0.49 (−0.68 to −0.31) | −0.28 | +1.00 (+0.85 to +1.17) | +1.31 |
| One recipe | 1.50 | +0.63 (+0.49 to +0.77) | +0.77 | −0.55 (−0.74 to −0.35) | −0.33 | +0.95 (+0.78 to +1.11) | +1.26 |
| One recipe | 2.00 | +0.59 (+0.45 to +0.74) | +0.75 | −0.60 (−0.79 to −0.40) | −0.37 | +0.90 (+0.74 to +1.06) | +1.22 |

In the two-recipe kitchen the learned gate completes fewer orders than the
heuristic at every cost. In the control it is within noise of the heuristic
up to cost 0.50 and trails it from 0.75 on. It sends far fewer messages
(5.73 to 31.89 per episode against about 93). In adjusted reward it trails the heuristic at costs 0
and 0.10 in the two-recipe kitchen and leads from 0.25 on; in the control
it is within noise at cost 0 and leads from 0.10 on. Adjusted-reward
differences, IQM with bootstrap 95% intervals:

| Kitchen | Cost | Learned − random | Learned − heuristic | Learned − silent | Always send − silent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two recipes | 0.00 | −1.29 (−3.07 to +0.61) | −10.48 (−12.64 to −8.48) | +18.88 (+16.24 to +21.20) | +29.36 (+26.88 to +31.60) |
| Two recipes | 0.10 | +1.57 (−0.29 to +3.40) | −3.83 (−5.99 to −1.95) | +16.43 (+13.69 to +18.72) | −10.64 (−13.12 to −8.40) |
| Two recipes | 0.25 | +2.17 (+0.09 to +4.02) | +5.53 (+3.04 to +7.52) | +12.14 (+9.18 to +14.48) | −70.64 (−73.12 to −68.40) |
| Two recipes | 0.50 | +2.98 (+0.39 to +5.54) | +21.92 (+18.67 to +24.83) | +5.76 (+2.44 to +8.82) | −170.64 (−173.12 to −168.40) |
| Two recipes | 0.75 | +3.53 (+1.20 to +5.91) | +40.36 (+37.44 to +43.28) | +1.37 (−1.61 to +4.16) | −270.64 (−273.12 to −268.40) |
| Two recipes | 1.00 | +3.54 (+0.69 to +6.06) | +61.18 (+57.89 to +64.54) | −0.58 (−3.98 to +2.26) | −370.64 (−373.12 to −368.40) |
| Two recipes | 1.50 | +5.40 (+2.90 to +7.98) | +105.96 (+102.68 to +109.50) | −1.65 (−4.76 to +1.35) | −570.64 (−573.12 to −568.40) |
| Two recipes | 2.00 | +5.78 (+3.31 to +8.15) | +152.23 (+148.46 to +155.92) | −1.95 (−4.83 to +0.78) | −770.64 (−773.12 to −768.40) |
| One recipe | 0.00 | +15.69 (+12.71 to +18.60) | +2.24 (−1.60 to +5.92) | +32.16 (+28.56 to +35.52) | +29.92 (+26.64 to +33.36) |
| One recipe | 0.10 | +15.04 (+11.99 to +17.96) | +7.70 (+3.97 to +11.20) | +27.99 (+24.40 to +31.30) | −10.08 (−13.36 to −6.64) |
| One recipe | 0.25 | +15.31 (+12.34 to +18.21) | +18.27 (+15.12 to +21.43) | +24.12 (+20.82 to +27.53) | −70.08 (−73.36 to −66.64) |
| One recipe | 0.50 | +15.71 (+12.73 to +18.66) | +37.33 (+33.94 to +40.64) | +19.05 (+15.73 to +22.40) | −170.08 (−173.36 to −166.64) |
| One recipe | 0.75 | +12.92 (+10.26 to +15.70) | +55.22 (+51.98 to +58.49) | +12.72 (+9.70 to +15.71) | −270.08 (−273.36 to −266.64) |
| One recipe | 1.00 | +13.51 (+11.12 to +15.97) | +77.29 (+74.21 to +80.31) | +10.63 (+7.82 to +13.55) | −370.08 (−373.36 to −366.64) |
| One recipe | 1.50 | +14.01 (+11.58 to +16.47) | +121.86 (+118.49 to +125.43) | +6.92 (+4.04 to +9.85) | −570.08 (−573.36 to −566.64) |
| One recipe | 2.00 | +13.82 (+11.46 to +16.15) | +166.26 (+162.46 to +170.02) | +3.31 (+0.62 to +6.04) | −770.08 (−773.36 to −766.64) |

The cost-0 check (learned − heuristic ≥ 0) fails in the two-recipe kitchen
(−10.48) and passes in the control. The held-out message budgets match
within 5% at every cost in both kitchens.

**The learned gate mixes more soups than silence.** In the two-recipe
kitchen silence ruins 0.51 soups per episode (mean) and the matched random
gate 0.41 to 0.77, but the learned gate ruins 1.07 to 1.21 at every cost.
We traced seeds 2000–2099 with the cost-0 gate refit from the same training
data. Every one of its 113 ruined soups came from a race in which no message
was sent on that tick or the one before. It sends at only 33% of its
eligible `add_onion` conflicts and 20% of its `add_tomato` ones, and spends
most of its messages on plating and fetching. Races between an onion and a
tomato carrier were fewer than under silence (3.49 against 4.22 per
episode) but more of them ended in a mix, about one in three against one in
eight. Our reading is that its other messages change when the agents reach
a pot, and its features (task, steps to target, lead) cannot tell a mixing
race from any other conflict, so it rarely pays for the one message that
would prevent it. This is an interpretation of the traces, not a tested
cause.

### Gate E in the custom kitchens

Gate E sees more than gate D. In the two-recipe kitchen its inputs add every
tomato task, a held tomato, the sender's recipe, and the mixing-race and
mixed-pot flags of [Gate D with a recipe feature](#gate-d-with-a-recipe-feature)
(`linear_input_names` in [`learned.py`](learned.py)). The one-recipe control
keeps the original inputs. The fit converged at every cost in both kitchens
(257 to 281 rounds).

**Two recipes, costs 0 to 1.0: Gate E stops every ruined soup.** It ruins
0.00 soups per episode at each of these costs, against 0.51 for silence and
1.07 to 1.21 for gate D (Gate E − silent −0.51, −0.58 to −0.45, by mean).
At cost 0 it completes as many orders as the heuristic (14.17 by mean for
both; IQM difference −0.02, −0.07 to +0.04) with 57.80 messages per episode
against the heuristic's 93.13 (means), and 0.50 (+0.41 to +0.62) more than gate D.
Its largest fitted gap between sending and silence is on path overlap
(+1.63 per 10 shared tiles), then the sender's steps (−0.78) and lead
(−0.67), then the mixing-race flag (+0.53). Through cost 1.0 it beats its
matched random gate on orders (+0.09 to +0.80).

**From cost 0.5 it sends almost nothing, and in the control that costs
orders.** In the one-recipe control Gate E sends 2.21 messages per episode
at cost 0.5 and none from cost 1.0, so it completes no more orders than
silence (13.46 by mean). Gate D still sends 7.93 to 14.55 messages there,
completes 14.68 to 14.95 orders, and beats silence on adjusted reward at
every cost. So messages were worth their cost and Gate E stopped anyway. Its
linear value cannot single out the few states where one message pays, which
the table can. In the two-recipe kitchen the same thing shows from cost 0.5
(−0.36 orders against gate D at 0.5, −0.49 at 1.5 and 2.0). At cost 1.5 and
above it is silent there too.

Completed orders per episode, paired differences: IQM with bootstrap 95%
interval, and the mean difference.

| Kitchen | Cost | Gate E − its random | Mean | Gate E − gate D | Mean | Gate E − heuristic | Mean | Gate E messages | Gate D messages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two recipes | 0.00 | +0.09 (+0.04 to +0.16) | +0.24 | +0.50 (+0.41 to +0.62) | +0.71 | −0.02 (−0.07 to +0.04) | +0.00 | 57.80 | 32.92 |
| Two recipes | 0.10 | +0.24 (+0.21 to +0.31) | +0.37 | +0.46 (+0.38 to +0.57) | +0.68 | −0.04 (−0.10 to +0.02) | −0.05 | 42.14 | 28.79 |
| Two recipes | 0.25 | +0.80 (+0.72 to +0.86) | +0.58 | +0.47 (+0.36 to +0.58) | +0.38 | −0.06 (−0.17 to +0.00) | −0.42 | 18.87 | 24.80 |
| Two recipes | 0.50 | +0.30 (+0.16 to +0.44) | +0.30 | −0.36 (−0.55 to −0.15) | −0.26 | −1.00 (−1.17 to −0.85) | −1.16 | 4.17 | 19.96 |
| Two recipes | 0.75 | +0.35 (+0.21 to +0.49) | +0.33 | −0.19 (−0.38 to +0.02) | −0.08 | −0.97 (−1.13 to −0.82) | −1.13 | 3.50 | 15.64 |
| Two recipes | 1.00 | +0.38 (+0.25 to +0.51) | +0.35 | −0.08 (−0.29 to +0.12) | −0.02 | −0.98 (−1.15 to −0.82) | −1.15 | 1.99 | 11.51 |
| Two recipes | 1.50 | +0.01 (−0.01 to +0.04) | +0.03 | −0.49 (−0.66 to −0.32) | −0.30 | −1.44 (−1.56 to −1.31) | −1.50 | 0.08 | 7.99 |
| Two recipes | 2.00 | +0.00 (+0.00 to +0.00) | +0.00 | −0.49 (−0.64 to −0.33) | −0.30 | −1.47 (−1.58 to −1.34) | −1.52 | 0.00 | 5.86 |
| One recipe | 0.00 | +0.37 (+0.21 to +0.51) | +0.25 | −0.04 (−0.22 to +0.13) | −0.01 | +0.07 (−0.12 to +0.25) | +0.02 | 53.86 | 25.26 |
| One recipe | 0.10 | +0.50 (+0.35 to +0.65) | +0.46 | −0.13 (−0.32 to +0.05) | −0.03 | −0.11 (−0.30 to +0.08) | −0.06 | 27.77 | 22.95 |
| One recipe | 0.25 | +0.49 (+0.39 to +0.64) | +0.68 | −0.56 (−0.74 to −0.36) | −0.29 | −0.60 (−0.76 to −0.38) | −0.33 | 10.85 | 19.88 |
| One recipe | 0.50 | −0.02 (−0.10 to +0.05) | −0.12 | −1.30 (−1.48 to −1.13) | −1.46 | −1.47 (−1.65 to −1.30) | −1.56 | 2.21 | 14.55 |
| One recipe | 0.75 | +0.02 (−0.03 to +0.06) | −0.02 | −1.06 (−1.24 to −0.89) | −1.36 | −1.48 (−1.66 to −1.32) | −1.59 | 0.32 | 12.17 |
| One recipe | 1.00 | +0.00 (+0.00 to +0.00) | +0.00 | −1.00 (−1.17 to −0.85) | −1.31 | −1.50 (−1.67 to −1.33) | −1.59 | 0.00 | 10.15 |
| One recipe | 1.50 | +0.00 (+0.00 to +0.00) | +0.00 | −0.95 (−1.11 to −0.78) | −1.26 | −1.50 (−1.67 to −1.33) | −1.59 | 0.00 | 8.59 |
| One recipe | 2.00 | +0.00 (+0.00 to +0.00) | +0.00 | −0.90 (−1.06 to −0.74) | −1.22 | −1.50 (−1.67 to −1.33) | −1.59 | 0.00 | 7.93 |

Adjusted reward, paired IQM differences with bootstrap 95% intervals:

| Kitchen | Cost | Gate E − its random | Gate E − gate D | Gate E − heuristic | Gate E − silent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two recipes | 0.00 | +1.73 (+0.79 to +3.18) | +10.08 (+8.24 to +12.32) | −0.40 (−1.44 to +0.72) | +28.96 (+26.80 to +31.12) |
| Two recipes | 0.10 | +5.09 (+4.36 to +6.40) | +8.18 (+6.48 to +10.29) | +4.35 (+3.17 to +5.56) | +24.62 (+22.58 to +26.68) |
| Two recipes | 0.25 | +15.53 (+14.05 to +16.67) | +10.64 (+8.48 to +12.90) | +16.16 (+14.25 to +17.51) | +22.78 (+20.29 to +24.78) |
| Two recipes | 0.50 | +6.02 (+3.34 to +8.76) | +1.43 (−2.25 to +5.39) | +23.36 (+20.20 to +26.48) | +7.19 (+4.26 to +9.99) |
| Two recipes | 0.75 | +7.11 (+4.43 to +9.79) | +5.98 (+2.51 to +9.56) | +46.34 (+43.10 to +49.44) | +7.35 (+4.43 to +10.07) |
| Two recipes | 1.00 | +7.58 (+5.08 to +10.06) | +8.28 (+4.46 to +11.99) | +69.46 (+65.83 to +73.01) | +7.70 (+5.00 to +10.20) |
| Two recipes | 1.50 | +0.32 (−0.13 to +0.86) | +2.06 (−0.90 to +5.16) | +108.02 (+104.98 to +111.54) | +0.41 (+0.03 to +0.87) |
| Two recipes | 2.00 | +0.00 (+0.00 to +0.00) | +1.95 (−0.78 to +4.83) | +154.18 (+150.70 to +157.88) | +0.00 (+0.00 to +0.00) |
| One recipe | 0.00 | +7.37 (+4.25 to +10.18) | −0.88 (−4.40 to +2.64) | +1.36 (−2.32 to +5.04) | +31.28 (+27.84 to +34.80) |
| One recipe | 0.10 | +10.14 (+7.16 to +12.92) | −2.99 (−6.57 to +0.60) | +4.71 (+1.01 to +8.36) | +25.00 (+21.65 to +28.26) |
| One recipe | 0.25 | +10.23 (+8.24 to +13.07) | −8.53 (−11.98 to −4.55) | +9.74 (+6.66 to +13.61) | +15.60 (+13.05 to +18.71) |
| One recipe | 0.50 | −0.44 (−1.97 to +1.07) | −19.75 (−22.95 to −16.51) | +17.58 (+14.72 to +20.39) | −0.70 (−2.25 to +0.87) |
| One recipe | 0.75 | +0.34 (−0.52 to +1.23) | −12.76 (−15.88 to −9.65) | +42.45 (+39.61 to +45.31) | −0.04 (−0.89 to +0.81) |
| One recipe | 1.00 | +0.00 (+0.00 to +0.00) | −10.63 (−13.55 to −7.82) | +66.66 (+63.88 to +69.42) | +0.00 (+0.00 to +0.00) |
| One recipe | 1.50 | +0.00 (+0.00 to +0.00) | −6.92 (−9.85 to −4.04) | +114.94 (+111.76 to +118.12) | +0.00 (+0.00 to +0.00) |
| One recipe | 2.00 | +0.00 (+0.00 to +0.00) | −3.31 (−6.04 to −0.62) | +162.95 (+159.32 to +166.74) | +0.00 (+0.00 to +0.00) |

Messages are means per held-out episode. The cost-0 check (Gate E −
heuristic ≥ 0 in adjusted reward) passes in the control (+1.36) and fails
narrowly in the two-recipe kitchen (−0.40, −1.44 to +0.72). Every matched
random gate sends within 5% of its gate's held-out messages except Gate E's
in the two-recipe kitchen at costs 1.0 and 1.5, where Gate E sends almost
nothing: 2.11 against 1.99 messages (6%) and 0.09 against 0.08 (14%). Both
gaps are 0.12 messages or less. The random rate is measured on the
calibration seeds, so what remains is the random gate sending slightly
differently on the held-out seeds at the same rate.

## Hidden intent (go/no-go)

To make intent genuinely hidden, we changed two things, both opt-in and off
by default, so every earlier result is unchanged:

- **Watching baseline** (`Controller(observe=True)`). A receiver that gets
  no message predicts its teammate's intent from the visible state only
  (what the teammate holds, its position and facing, the pots and counters)
  with the public rule: the teammate's nearest candidate task by route.
  It gives way to the prediction exactly as it would to a message. A
  message, when sent, replaces the prediction. Watching is the new
  baseline; blind silence is kept as a reference.
- **Private choices** (`Controller(private_choice=True)`). An agent holding
  an ingredient draws its target pot at random from the pots it can use,
  instead of taking the nearest. In the two-recipe kitchen an empty-handed
  agent also draws which ingredient to fetch. A choice is kept until it is
  done or no longer available (including when the agent gives way), and the
  k-th draw of agent i uses `Random(f"private:{seed}:{i}:{k}")`, so paired
  runs draw the same values until they diverge. The watcher still predicts
  with the nearest rule, so it is wrong whenever a private choice differs.
  The one-recipe control uses the same private-choice script.

Every condition uses the primary script (`set_down` and `fetch_limit`).

**GO criteria.** (a) In the two-recipe kitchen, always-send beats watching
by at least 20 IQM team reward (one soup), with a paired bootstrap interval
that excludes zero. (b) The difference-in-differences, (always-send −
watching with two recipes) − (always-send − watching with one), is above
zero with an interval that excludes zero. For (b) the two kitchens are
bootstrapped independently: each of 2000 resamples draws held-out seeds with
replacement for the two-recipe kitchen (from `Random(0)`, the stream every
paired comparison uses) and, separately, for the one-recipe kitchen (from
`Random(1)`), takes each kitchen's paired IQM difference on its own resample
and subtracts. The interval is the 2.5th to 97.5th percentile of those
differences (`experiments.difference_in_differences`).

### Design iteration (calibration seeds 100–199 only)

We tried how often private choices happen, which choices are private, and
two wider layouts before the held-out run. Always-send − watching, IQM team
reward (bootstrap 95% interval for the two-recipe kitchen):

| Variant | Two recipes | One recipe | Difference |
| --- | ---: | ---: | ---: |
| No private choices (nearest-task script) | +0.00 (−2.8 to +0.8) | −3.60 | +3.6 |
| Private pot and ingredient (chosen design) | −8.80 (−16.0 to −2.8) | +2.80 | −11.6 |
| Private pot only | −0.40 (−4.0 to +3.6) | +2.80 | −3.2 |
| Private ingredient only | −11.20 (−18.0 to −6.8) | −3.60 | −7.6 |
| Pot and ingredient, private half the time | −9.60 (−15.6 to −4.8) | −0.80 | −8.8 |
| Pot only, private half the time | −0.80 (−5.2 to +0.8) | −0.80 | 0.0 |
| Pot and ingredient, ingredient drawn ignoring messages | −2.00 (−9.6 to +6.4) | +2.80 | −4.8 |
| Pot and ingredient, all draws ignoring messages | −1.60 | +1.60 | −3.2 |
| 9-wide kitchen, pots at both ends, pot only / both | +0.00 / +0.00 | −1.20 / −1.20 | +1.2 / +1.2 |
| 9-wide corridor kitchen, pot only / both | −0.80 / +1.20 | +1.20 / +1.20 | −2.0 / 0.0 |

No variant came near +20. Watching cut ruined soups to 0.00 in every
variant, so the stake that is unique to two recipes, a mixed pot, was
already gone without messages. We kept the design as specified (private
pot and ingredient, every draw private, the original layout) rather than
pick a variant on a statistic that never approached the bar. The variant
code was scratch only and is not in the repository.

### Held-out result: NO-GO

`experiments.py hidden-intent` ran once on held-out seeds 2000–2499 (about
4 minutes, one process). See
[hidden-intent-results.json](hidden-intent-results.json).

| Kitchen | Condition | Team reward IQM (95% CI) | Mean | Orders (IQM) | Ruined soups (mean) | Messages (IQM) | Watcher wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two recipes | Blind silent | 245.92 (243.84 to 247.60) | 244.56 | 12.30 | 0.212 | 0 | — |
| Two recipes | Watching | 276.40 (274.72 to 278.08) | 273.52 | 13.82 | 0.000 | 0 | 16.9% |
| Two recipes | Always send | 264.00 (260.80 to 267.04) | 263.24 | 13.20 | 0.000 | 400 | — |
| Two recipes | Heuristic | 276.00 (274.32 to 277.68) | 273.68 | 13.80 | 0.000 | 80.50 | 20.0% |
| One recipe | Blind silent | 282.16 (279.52 to 284.08) | 281.00 | 14.11 | 0.000 | 0 | — |
| One recipe | Watching | 297.76 (294.64 to 300.80) | 297.92 | 14.89 | 0.000 | 0 | 11.1% |
| One recipe | Always send | 296.48 (293.60 to 299.52) | 297.44 | 14.82 | 0.000 | 400 | — |
| One recipe | Heuristic | 298.96 (296.08 to 302.00) | 298.72 | 14.95 | 0.000 | 75.28 | 13.2% |

"Watcher wrong" is the share of ticks on which the receiver had no message
and its prediction differed from the intent the sender chose. Under always
send every receiver has a message, so there are no predictions.

Paired differences, IQM with bootstrap 95% intervals, and the mean
difference:

| Kitchen | Comparison | Team reward | Mean | Orders | Mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Two recipes | Watching − blind silent | +30.48 (+28.00 to +33.28) | +28.96 | +1.52 (+1.40 to +1.66) | +1.45 |
| Two recipes | **Always send − watching** | **−12.40 (−15.76 to −9.04)** | −10.28 | −0.62 (−0.79 to −0.45) | −0.51 |
| Two recipes | Heuristic − watching | −0.40 (−2.32 to +1.44) | +0.16 | −0.02 (−0.12 to +0.07) | +0.01 |
| Two recipes | Always send − blind silent | +18.08 (+14.64 to +21.68) | +18.68 | +0.90 (+0.73 to +1.08) | +0.93 |
| One recipe | Watching − blind silent | +15.60 (+12.56 to +19.36) | +16.92 | +0.78 (+0.63 to +0.97) | +0.85 |
| One recipe | **Always send − watching** | **−1.28 (−4.08 to +1.52)** | −0.48 | −0.06 (−0.20 to +0.08) | −0.02 |
| One recipe | Heuristic − watching | +1.20 (−0.88 to +3.52) | +0.80 | +0.06 (−0.04 to +0.18) | +0.04 |
| One recipe | Always send − blind silent | +14.32 (+11.04 to +18.16) | +16.44 | +0.72 (+0.55 to +0.91) | +0.82 |

Difference-in-differences of always-send − watching, two recipes minus one:
**−11.12 (−15.44 to −6.64)** by IQM, −9.80 (−12.88 to −6.72) by mean.

Both criteria fail. (a) Always-send loses 12.40 to watching in the
two-recipe kitchen instead of gaining 20. (b) The difference-in-differences
is below zero, with an interval that excludes zero: messages are worth
less, not more, where the recipe is hidden.

**Why.** Two things in these traces:

1. *The visible state reveals intent at the moment it matters.* A soup is
   ruined only when an onion and a tomato go into the same empty pot on the
   same tick, and on that tick both carriers stand next to the pot, so the
   pot is each one's nearest and the public prediction is right. Watching
   alone removed every ruined soup (0.212 per episode blind, 0.000
   watching), even though the watcher was wrong on 16.9% of ticks. A wrong
   guess about a far-off choice is corrected by the pots' contents before
   it ruins anything: once a pot holds onions, a tomato carrier no longer
   targets it. (This is our reading of the traces; we did not count wrong
   predictions by distance.)
2. *Exact messages make the receiver switch ingredients.* The only thing a
   message changes is the give-way test. Told that the sender is heading
   for the crate it also chose, the receiver gives way and draws the other
   ingredient, and the two then cross through the one-tile gap between the
   pots. Blocked moves rise from 97.9 per episode watching to 112.1 always
   sending. Seed 2097: at tick 0 agent 0 at (1,1), next to the onion crate,
   has privately chosen onions; agent 1 at (4,3) announces
   `fetch_onion (3,0)`, so agent 0 gives way and switches to tomatoes. The
   watcher instead predicts agent 1's nearest crate, tomatoes, sees no
   conflict and fetches onions; on the next tick agent 1, watching agent 0,
   switches to tomatoes itself. Each then fetches from its own side, and the
   watching episode earns 320 against 220 with messages. In the one-recipe
   kitchen a receiver that gives way at a crate takes the other onion crate,
   so messages cost nothing there.

The heuristic sends 80.50 messages per episode and lands within noise of
watching in both kitchens.

**Recommendation.** Do not refit gate D or run the sweep on this design.
With this controller a message can only make the receiver give way, and
the visible state already supplies what that test needs, so no gate can
beat watching by a soup. A kitchen where hidden intent pays would need a
receiver that uses the message for something watching cannot do, such as
committing early to a far pot before the teammate's choice is visible, or
costs that are paid before the pot reveals the choice. That is a change to
the controller, not to the gate. Gate E was not run on this design.

## Controlling observability (go/no-go)

The hidden-intent check above hid intent through the task, and the watcher
still saw enough. Here the task stays public (the nearest-task script,
`private_choice=False`, with the primary script) and we instead control how
much of the teammate the watcher can observe. This is a test of
observability, not of a harder task. The watcher's observation level is an
opt-in option (`Controller(observe=True, observe_level=...)`); the default,
`None`, keeps the original watcher and its results:

- `full`: sees the teammate's position, facing and held item, as before.
- `hidden_item`: sees the teammate's position and whether it holds
  something, but not what. An empty-handed teammate is predicted with the
  public rule, since empty hands are visible. A teammate holding something
  is assumed to carry an ingredient the watcher cannot name to its nearest
  pot with room, so the watcher treats any ingredient it would add to that
  pot as a conflict.
- `view`: sees the teammate fully only within `view_range` tiles of
  Manhattan distance, and predicts nothing beyond. We use range 1: the
  teammate is seen only when adjacent.
- `blind`: never predicts, which plays exactly like silence without
  watching.

A message always replaces the prediction. So always-send is one condition
at every level.

**Manipulation check.** A conflict tick is a tick with no message on which
the sender's actual intent conflicts with what the receiver would choose
with no information. The watcher misses the conflict when its prediction
does not conflict with that choice, so it cannot give way. We report the
missed share of conflict ticks alongside the exact-match error over all
ticks.

**Calibration (seeds 100–199 only).** For `hidden_item` we compared two
public rules: the unknown-ingredient rule above and predicting nothing
while the teammate holds something. We kept the rule that makes the better
watcher, since a weaker one would inflate the value of messages: 258.8 IQM
team reward against 254.0 in the two-recipe kitchen, with 0.00 ruined soups
against 0.56. For `view` we tried ranges 1 to 5. The watcher missed 80% of
conflicts at range 1, 22% at range 2, 3% at range 3 and almost none beyond.
The kitchen is small, so from range 2 on the watcher plays like `full`
(always-send − watching −2.00 at range 2 and 0.00 from range 3). Range 1 is
the only range at which the watcher misses at least half of the conflicts,
so we chose it. The calibration table showed the gains too, so this choice
was not blind to them. Ordered by the calibration miss rate, the levels are
`full` (0%), `hidden_item` (57%), `view` range 1 (80%) and `blind` (100%).
So `view` range 1 is the most limited level that still predicts.

**GO criteria, fixed before the held-out run.** (a) The missed-conflict
rate rises from `full` to `hidden_item` and from `full` to `view`. (b) In
the two-recipe kitchen, always-send − watching is near zero at `full`
(interval includes zero, or the IQM is within 5 points), and at least +20
IQM with an interval excluding zero at `view` range 1. (c) We report the
trend across levels with a paired bootstrap interval on the gain at each
level minus the gain at `full`. All four conditions share the held-out
seeds, so one resample of seeds is used for all of them.

### Held-out result: GO

`experiments.py observability` ran once on held-out seeds 2000–2499
(about 10 minutes, one process). See
[observability-results.json](observability-results.json).

Two recipes, levels ordered by how much the watcher sees:

| Level | Watching IQM (95% CI) | Mean | Orders (IQM) | Ruined (mean) | Missed conflicts | Wrong, all ticks | Always send − watching | Mean | Heuristic − watching | Heuristic messages (IQM) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 280.88 (280.00 to 282.40) | 283.56 | 14.04 | 0.000 | 0.0% | 7.3% | −0.08 (−1.20 to +1.04) | −0.20 | +0.00 (+0.00 to +0.00) | 92.58 |
| Hidden item | 263.28 (260.32 to 266.16) | 261.96 | 13.16 | 0.000 | 58.0% | 63.3% | +17.52 (+14.56 to +20.64) | +21.40 | +17.12 (+14.24 to +20.16) | 90.56 |
| View, range 1 | 252.96 (250.48 to 255.60) | 253.84 | 12.65 | 0.634 | 79.8% | 65.3% | **+27.84 (+24.96 to +30.72)** | +29.52 | +27.28 (+24.64 to +30.08) | 92.28 |
| Blind | 251.44 (249.68 to 253.68) | 252.88 | 12.57 | 0.508 | 100% | 91.3% | +29.36 (+26.88 to +31.60) | +30.48 | +29.36 (+26.88 to +31.60) | 92.85 |

Always-send itself scores 280.80 (280.00 to 282.32) IQM, mean 283.36, 14.04
orders, 0.000 ruined soups and 400 messages. Orders, always-send −
watching: −0.00 at full, +0.88 with the item hidden, +1.39 at view range 1
and +1.47 blind.

One recipe (secondary reference):

| Level | Watching IQM (95% CI) | Mean | Orders (IQM) | Missed conflicts | Always send − watching | Mean | Heuristic − watching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 302.72 (299.76 to 305.84) | 301.24 | 15.14 | 0.0% | −0.40 (−2.96 to +2.16) | −0.28 | +0.00 |
| Hidden item | 274.40 (272.72 to 276.16) | 271.84 | 13.72 | 76.5% | +27.92 (+24.56 to +31.36) | +29.12 | +27.36 (+23.84 to +30.80) |
| View, range 1 | 275.36 (273.60 to 277.12) | 272.00 | 13.77 | 85.0% | +26.96 (+23.60 to +30.24) | +28.96 | +26.80 (+23.44 to +30.24) |
| Blind | 272.40 (270.48 to 274.16) | 269.16 | 13.62 | 100% | +29.92 (+26.64 to +33.36) | +31.80 | +29.92 (+26.64 to +33.36) |

Always-send scores 302.32 IQM with 400 messages, and the one-recipe kitchen
has no ruined soups.

**The criteria.** (a) In the two-recipe kitchen the missed-conflict rate
rises from 0% at full by +58.0 points (+57.1 to +59.1) with the item hidden
and by +79.8 points (+79.3 to +80.2) at view range 1. (b) At full,
always-send − watching is −0.08 with an interval that includes zero. At
view range 1 it is +27.84 (+24.96 to +30.72). (c) The trend is monotonic in
the two-recipe kitchen. The gain over its value at full is +17.60 (+14.56
to +20.72) with the item hidden, +27.92 (+24.96 to +30.80) at view range 1
and +29.44 (+26.96 to +31.68) blind. **GO.**

**What this shows, and what it does not.**
- Messages are worth as much as the watcher cannot see. The more conflicts
  watching misses, the more messages add, from nothing at full to the
  whole blind gain.
- This is not specific to two recipes. The one-recipe kitchen shows the
  same pattern: +26.96 at view range 1 and +27.92 with the item hidden.
  Hiding the item costs less in the two-recipe kitchen (+17.52), because
  the unknown-ingredient rule still makes the watcher avoid the teammate's
  nearest pot. In the one-recipe kitchen additions never conflict, so that
  rule protects nothing.
- The heuristic gate recovers almost all of always-send's gain at every
  level with 91 to 97 messages per episode (IQM) instead of 400.

**If a learned gate is refit on this design.** It is not refit here. Its
eligibility and features would have to include what the receiver can see,
for example whether the teammate is in view and whether its held item is
visible. The current features (task, steps to target, lead) are the same
whether or not the receiver can already infer the message. Both learned
gates were later refit on this design: see [Gate D with visibility
features](#gate-d-with-visibility-features) and [Gate E at each observation
level](#gate-e-at-each-observation-level).

## Gate D with visibility features

Gate D was refit on the observability design: the two-recipe kitchen with
the public nearest-task script, the primary script and a watching receiver
(`observe=True`) at each observation level (full, item hidden, view range
1, blind). It was fit at every message cost on training seeds 1000–1999,
and evaluated on held-out seeds 2000–2499 against watching (the silent
gate), always-send, the heuristic and a random gate. The random gate has
the learned gate's eligibility and its message budget. Gate E is fit
on the same probes with its own matched random gate; see [Gate E at each
observation level](#gate-e-at-each-observation-level). Adding it left every
gate D number in the results file unchanged.

**Visibility features** (`send_features(..., visibility=True)`, off by
default). Three flags follow the original (task, steps, lead):

- *in view*: the receiver has the sender in view at its observation level
  and range.
- *item visible*: the receiver can see what the sender holds. With the item
  hidden, empty hands still count as visible.
- *prediction covers*: the receiver's watcher prediction targets the
  sender's tile, and every task the receiver could choose that conflicts
  with the sender's intent also conflicts with the prediction. The
  receiver's give-way test would then give the same answer without the
  message, so the message is redundant.

Each flag uses only what the sender knows: both positions, its own held
item, the kitchen, the receiver's public observation level and range, and
the public prediction rule, which the sender can run on the state the
receiver sees. Eligibility is unchanged. The fit without visibility (the
original features) is an ablation. Both fits use the same training
rollouts, recorded once with the longer features and projected for the
ablation (`collect_send_probes(..., project=...)`).

**Run time.** One (level, cost) cell took 11 minutes on 6 workers,
including that level's training rollouts. The grid of four levels and
eight costs (0 to 2, the custom-kitchen sweep grid) took 59 minutes on 6
workers (`python gate_visibility.py --workers 6`). With Gate E it took
200 minutes on 5 workers while other runs shared the machine. See
[gate-visibility-results.json](gate-visibility-results.json).

![Messages and orders per episode against observation level, one line per gate, at message cost 0.1](figures/gate-visibility.png)

The figure is drawn at cost 0.1; the tables below give every cost. At
blind, the gates reproduce the two-recipe rows of the custom-kitchen sweep
exactly, since a blind watcher plays like silence.

**Primary comparison: orders, learned minus matched random, at view range
1.** Paired differences in completed orders per episode (IQM with bootstrap
95% interval, and mean), with the adjusted-reward difference at each cost:

| Cost | Learned − random, orders | Mean | Learned − random, adjusted reward | Mean | Learned messages (IQM) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | +0.02 (−0.12 to +0.14) | −0.04 | +0.33 (−2.37 to +2.77) | −0.82 | 21.89 |
| 0.10 | +0.09 (−0.04 to +0.21) | +0.02 | +1.75 (−0.94 to +4.17) | +0.34 | 19.60 |
| 0.25 | +0.04 (−0.10 to +0.18) | +0.02 | +0.64 (−2.01 to +3.34) | +0.45 | 17.20 |
| 0.50 | +0.22 (+0.09 to +0.33) | +0.16 | +3.96 (+1.48 to +6.26) | +3.17 | 14.13 |
| 0.75 | +0.21 (+0.07 to +0.35) | +0.13 | +3.77 (+1.10 to +6.50) | +2.63 | 11.72 |
| 1.00 | +0.26 (+0.13 to +0.40) | +0.20 | +5.30 (+2.67 to +7.99) | +3.98 | 10.24 |
| 1.50 | +0.34 (+0.20 to +0.47) | +0.25 | +6.87 (+4.22 to +9.36) | +5.05 | 8.03 |
| 2.00 | +0.22 (+0.08 to +0.36) | +0.14 | +4.62 (+2.13 to +7.17) | +2.97 | 6.53 |

The learned gate beats random sending from cost 0.50 on (+0.21 to +0.34
orders, intervals above zero) and is within noise of it at costs 0 to
0.25. After the Holm correction of [Primary tests for the new
designs](#primary-tests-for-the-new-designs), only costs 1.0 and 1.5
survive.

**Messages per episode (IQM)**: learned with visibility / learned without
/ matched random:

| Cost | Full: learned / no visibility / random | Item hidden: learned / no visibility / random | View range 1: learned / no visibility / random | Blind: learned / no visibility / random |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.00 / 0.00 / 0.00 | 14.01 / 14.01 / 15.24 | 21.89 / 26.32 / 22.99 | 31.89 / 31.89 / 33.37 |
| 0.10 | 0.00 / 0.00 / 0.00 | 12.78 / 12.78 / 14.22 | 19.60 / 22.29 / 20.46 | 27.89 / 27.89 / 29.05 |
| 0.25 | 0.00 / 0.00 / 0.00 | 10.01 / 10.01 / 11.36 | 17.20 / 18.65 / 18.19 | 23.96 / 23.96 / 25.18 |
| 0.50 | 0.00 / 0.00 / 0.00 | 8.02 / 8.02 / 8.77 | 14.13 / 14.21 / 14.70 | 19.18 / 19.18 / 20.21 |
| 0.75 | 0.00 / 0.00 / 0.00 | 6.58 / 6.58 / 7.08 | 11.72 / 11.63 / 12.22 | 15.04 / 15.04 / 15.73 |
| 1.00 | 0.00 / 0.00 / 0.00 | 5.90 / 5.90 / 6.10 | 10.24 / 10.29 / 10.56 | 11.14 / 11.14 / 11.73 |
| 1.50 | 0.00 / 0.00 / 0.00 | 5.00 / 5.00 / 5.17 | 8.03 / 7.86 / 8.12 | 7.78 / 7.78 / 8.15 |
| 2.00 | 0.00 / 0.00 / 0.00 | 4.11 / 4.11 / 4.27 | 6.53 / 6.48 / 6.76 | 5.73 / 5.73 / 5.89 |

The learned gate sends nothing at full observation at every cost, with or
without visibility features. There a message never changes what the
receiver does, so its paired replays give identical returns and ties stay
silent. It sends more as the watcher sees less: at cost 0.10, 12.78 with
the item hidden, 19.60 at view range 1 and 27.89 blind.

**Orders, learned minus matched random, at every level:**

| Cost | Full | Item hidden | View range 1 | Blind |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | +0.00 (+0.00 to +0.00) | +0.41 (+0.36 to +0.48) | +0.02 (−0.12 to +0.14) | −0.06 (−0.15 to +0.03) |
| 0.10 | +0.00 (+0.00 to +0.00) | +0.44 (+0.39 to +0.51) | +0.09 (−0.04 to +0.21) | +0.08 (−0.01 to +0.17) |
| 0.25 | +0.00 (+0.00 to +0.00) | +0.48 (+0.40 to +0.53) | +0.04 (−0.10 to +0.18) | +0.11 (+0.01 to +0.20) |
| 0.50 | +0.00 (+0.00 to +0.00) | +0.58 (+0.52 to +0.63) | +0.22 (+0.09 to +0.33) | +0.17 (+0.03 to +0.31) |
| 0.75 | +0.00 (+0.00 to +0.00) | +0.64 (+0.57 to +0.70) | +0.21 (+0.07 to +0.35) | +0.20 (+0.06 to +0.34) |
| 1.00 | +0.00 (+0.00 to +0.00) | +0.64 (+0.57 to +0.71) | +0.26 (+0.13 to +0.40) | +0.19 (+0.03 to +0.33) |
| 1.50 | +0.00 (+0.00 to +0.00) | +0.59 (+0.50 to +0.69) | +0.34 (+0.20 to +0.47) | +0.24 (+0.11 to +0.39) |
| 2.00 | +0.00 (+0.00 to +0.00) | +0.56 (+0.47 to +0.66) | +0.22 (+0.08 to +0.36) | +0.28 (+0.14 to +0.41) |

With the item hidden the learned gate beats random sending by +0.41 to
+0.64 orders at every cost. Up to cost 1 its orders are within noise of
the heuristic's (IQM differences −0.02 to −0.03, intervals reaching zero;
the mean differences grow from −0.05 to −0.25) with 4 to 14 messages
instead of about 91. At view range 1 and blind it beats random only from
cost 0.25 or 0.50 on, and trails the heuristic by 0.5 to 1.0 orders.

**With versus without visibility features, at view range 1:**

| Cost | Orders, with − without | Mean | Adjusted reward, with − without | Mean | Messages with / without (IQM) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | −0.02 (−0.11 to +0.08) | −0.06 | −0.40 (−2.16 to +1.52) | −1.16 | 21.89 / 26.32 |
| 0.10 | −0.02 (−0.11 to +0.09) | −0.02 | −0.06 (−1.87 to +2.05) | −0.22 | 19.60 / 22.29 |
| 0.25 | +0.04 (−0.08 to +0.17) | +0.05 | +1.14 (−1.23 to +3.47) | +1.34 | 17.20 / 18.65 |
| 0.50 | +0.03 (−0.08 to +0.15) | +0.05 | +0.42 (−1.76 to +2.69) | +0.97 | 14.13 / 14.21 |
| 0.75 | +0.01 (−0.10 to +0.12) | −0.01 | −0.17 (−2.17 to +1.90) | −0.24 | 11.72 / 11.63 |
| 1.00 | −0.01 (−0.12 to +0.10) | −0.01 | −0.26 (−2.38 to +1.77) | −0.26 | 10.24 / 10.29 |
| 1.50 | +0.02 (−0.09 to +0.12) | +0.01 | +0.04 (−1.86 to +1.88) | −0.19 | 8.03 / 7.86 |
| 2.00 | +0.03 (−0.09 to +0.14) | +0.01 | +0.38 (−1.70 to +2.40) | +0.20 | 6.53 / 6.48 |

The visibility features change nothing measurable. With the item hidden,
and at full and blind, the two fits are identical. There the flags are
fixed by the original features: at full and blind they are constant, and
with the item hidden "item visible" is fixed by whether the task carries
something. At view range 1 the three flags collapse to one bit. In a
sample of 5,649 eligible training decisions (seeds 1000–1059, sending at
rate 0.5), 83% were out of view, with all three flags off, and 17% were in
view, with all three on. Splitting on that bit cut messages at cost 0
(21.89 against 26.32) and 0.10, but did not change orders or adjusted
reward: every difference has an interval that includes zero. A message to
an adjacent receiver is redundant, but there are few of them, and gate D
already sends at only some eligible conflicts.

**Adjusted reward (IQM) at view range 1**, with learned minus heuristic:

| Cost | Watching | Always send | Heuristic | Learned | Learned, no visibility | Matched random | Learned − heuristic |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 252.96 | 280.80 | 280.24 | 267.12 | 267.52 | 266.79 | −13.12 (−16.00 to −10.72) |
| 0.10 | 252.96 | 240.80 | 271.27 | 265.51 | 265.57 | 263.76 | −5.76 (−8.62 to −3.47) |
| 0.25 | 252.96 | 180.80 | 257.81 | 260.51 | 259.37 | 259.87 | +2.70 (−0.01 to +5.34) |
| 0.50 | 252.96 | 80.80 | 235.19 | 258.77 | 258.35 | 254.81 | +23.58 (+20.80 to +26.03) |
| 0.75 | 252.96 | −19.20 | 212.72 | 255.03 | 255.20 | 251.26 | +42.30 (+39.16 to +45.46) |
| 1.00 | 252.96 | −119.20 | 190.27 | 253.57 | 253.83 | 248.27 | +63.30 (+60.04 to +66.45) |
| 1.50 | 252.96 | −319.20 | 144.72 | 252.26 | 252.22 | 245.39 | +107.55 (+104.01 to +111.00) |
| 2.00 | 252.96 | −519.20 | 98.50 | 248.52 | 248.14 | 243.90 | +150.02 (+146.14 to +153.90) |

**Recommendation.** The learned gate does what this design asks of it. It
is silent when the receiver can see everything, sends more as the receiver
sees less, and beats budget-matched random sending at the primary level
from cost 0.50 on. It beats random sending at every cost with the item
hidden. The visibility features are not what makes it work. The original
features already separate the cases in these kitchens, so we would not
keep the new flags as a claimed contribution. They are worth keeping as an
option for a design where being in view varies independently of the task
and distance, for example a larger view range in a larger kitchen. The
gap to the heuristic at view range 1 and blind (0.5 to 0.6 orders at cost
0.10) is the same gap the custom-kitchen sweep found. Closing it needs
features that tell a mixing race from other conflicts, not visibility.
(Gate E, below, closes it up to cost 0.50 at view range 1.)

### Gate E at each observation level

Gate E's inputs here are the two-recipe inputs of [Gate E in the custom
kitchens](#gate-e-in-the-custom-kitchens) plus the three visibility flags
above, as numbers (`linear_input_names` in [`learned.py`](learned.py)). The
fit converged at every level and cost (249 to 281 rounds). Blind gives the
same episodes as the two-recipe kitchen sweep, so its Gate E results are
the same as there.

**Full view: silent, like gate D.** Gate E sends no messages at any cost
when the receiver sees everything.

**View range 1, costs 0 to 0.50: Gate E shows no detectable loss of orders
against the heuristic with fewer messages, and ruins no soups.** It is
slightly ahead at cost 0 (+0.09, +0.01 to +0.15) and within noise from 0.10
to 0.50 (at 0.50 the interval just reaches zero: −0.01, −0.09 to +0.00,
mean −0.09). It sends
60.23 messages per episode at cost 0 and 8.94 at cost 0.50, against the
heuristic's 92.48. It ruins no soups, against 0.63 for watching and 1.23 to
1.39 for gate D, and completes 0.67 to 0.77 more orders than gate D. It beats
its matched random gate at every cost up to 1.0 (+0.11 to +1.09), and all
but cost 0 survive the Holm correction. From cost
0.75 it sends under 2 messages and falls behind the heuristic.

**Item hidden: as good as the heuristic at cost 0, then silent too early.**
At cost 0 Gate E matches the heuristic and gate D on orders. It sends 14.42
messages at cost 0.10 and 4.11 at 0.25, and none from 0.50. Gate D keeps
sending 4 to 9 messages there and completes 0.68 to 0.84 more orders than
Gate E at costs 0.50 and above. This is the shutdown seen in the one-recipe
control: messages were still worth their cost, and the linear value did not
find the states where they were.

Completed orders per episode, paired IQM differences with bootstrap 95%
intervals and the mean difference; messages and ruined soups are means per
held-out episode:

| Level | Cost | Gate E − its random | Gate E − gate D | Mean | Gate E − heuristic | Mean | Gate E messages | Gate D messages | Gate E ruined | Gate D ruined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| View range 1 | 0.00 | +0.11 (+0.04 to +0.19) | +0.75 (+0.61 to +0.90) | +0.97 | +0.09 (+0.01 to +0.15) | +0.10 | 60.23 | 22.93 | 0.00 | 1.23 |
| View range 1 | 0.10 | +0.40 (+0.33 to +0.48) | +0.69 (+0.55 to +0.84) | +0.97 | +0.06 (−0.01 to +0.12) | +0.10 | 36.13 | 20.50 | 0.00 | 1.28 |
| View range 1 | 0.25 | +0.63 (+0.57 to +0.71) | +0.77 (+0.63 to +0.91) | +0.95 | +0.02 (−0.06 to +0.08) | +0.02 | 24.66 | 18.03 | 0.00 | 1.37 |
| View range 1 | 0.50 | +1.09 (+1.03 to +1.15) | +0.67 (+0.56 to +0.80) | +0.83 | −0.01 (−0.09 to +0.00) | −0.09 | 8.94 | 14.85 | 0.00 | 1.39 |
| View range 1 | 0.75 | +0.51 (+0.37 to +0.64) | +0.01 (−0.19 to +0.22) | −0.02 | −0.78 (−0.94 to −0.64) | −1.04 | 1.63 | 12.20 | 0.00 | 1.45 |
| View range 1 | 1.00 | +0.25 (+0.15 to +0.35) | −0.27 (−0.47 to −0.08) | −0.22 | −1.08 (−1.24 to −0.94) | −1.24 | 0.57 | 10.51 | 0.26 | 1.45 |
| View range 1 | 1.50 | +0.00 (+0.00 to +0.00) | −0.58 (−0.74 to −0.39) | −0.43 | −1.36 (−1.50 to −1.23) | −1.46 | 0.00 | 8.11 | 0.63 | 1.42 |
| View range 1 | 2.00 | +0.00 (+0.00 to +0.00) | −0.45 (−0.63 to −0.27) | −0.30 | −1.36 (−1.50 to −1.23) | −1.46 | 0.00 | 6.66 | 0.63 | 1.38 |
| Item hidden | 0.00 | +0.02 (−0.03 to +0.08) | +0.02 (−0.02 to +0.07) | +0.05 | −0.00 (−0.02 to +0.01) | −0.01 | 63.17 | 14.89 | 0.00 | 0.00 |
| Item hidden | 0.10 | +0.41 (+0.34 to +0.46) | +0.00 (−0.09 to +0.00) | −0.08 | −0.02 (−0.11 to +0.00) | −0.13 | 14.42 | 13.83 | 0.00 | 0.00 |
| Item hidden | 0.25 | +0.55 (+0.45 to +0.65) | −0.16 (−0.23 to −0.06) | −0.30 | −0.19 (−0.30 to −0.10) | −0.44 | 4.11 | 11.07 | 0.00 | 0.00 |
| Item hidden | 0.50 | +0.00 (+0.00 to +0.00) | −0.84 (−0.98 to −0.69) | −0.87 | −0.86 (−1.01 to −0.71) | −1.00 | 0.00 | 8.66 | 0.00 | 0.00 |
| Item hidden | 0.75 | +0.00 (+0.00 to +0.00) | −0.84 (−0.98 to −0.69) | −0.81 | −0.86 (−1.01 to −0.71) | −1.00 | 0.00 | 6.95 | 0.00 | 0.00 |
| Item hidden | 1.00 | +0.00 (+0.00 to +0.00) | −0.84 (−0.97 to −0.68) | −0.74 | −0.86 (−1.01 to −0.71) | −1.00 | 0.00 | 6.05 | 0.00 | 0.00 |
| Item hidden | 1.50 | +0.00 (+0.00 to +0.00) | −0.75 (−0.91 to −0.60) | −0.66 | −0.86 (−1.01 to −0.71) | −1.00 | 0.00 | 5.12 | 0.00 | 0.00 |
| Item hidden | 2.00 | +0.00 (+0.00 to +0.00) | −0.68 (−0.83 to −0.54) | −0.60 | −0.86 (−1.01 to −0.71) | −1.00 | 0.00 | 4.18 | 0.00 | 0.00 |

Gate D here is the visibility gate (`learned`). In adjusted reward Gate E
beats the heuristic at every level and every cost from 0.10, since it sends
far fewer messages. At view range 1 it also does at cost 0 (+1.84, +0.24
to +2.96). Gate D does so only from cost 0.10 at full and with the item
hidden, from 0.50 at view range 1 and from 0.25 blind.

## Gate D with a recipe feature

The gate D visibility section ended with a guess: gate D trails the
heuristic at view range 1 and blind because its features cannot tell a
mixing race from other conflicts. We tested that guess. Same design as
that section: the two-recipe kitchen with the primary script, a watching
receiver at each observation level, training seeds 1000–1999, the random
gate's rate calibrated on seeds 100–199, and evaluation on held-out seeds
2000–2499. Gate E (approximate Q) was not run on this design.

**Recipe features** (`send_features(..., recipe=True)`, off by default).
Three entries follow the original (task, steps, lead):

- *recipe*: the ingredient the sender is adding (`Intent.recipe`: none,
  onion or tomato).
- *mixing race*: the teammate could choose a task that conflicts with the
  sender's only because it adds a different ingredient to the same pot.
- *mixed pot*: some pot holds a soup with more than one kind of
  ingredient. No order accepts such a soup.

Each entry uses only what the sender knows: its own intent, the teammate's
visible held item and the kitchen, which is the same information
`competition_distances` and the heuristic use. Eligibility is unchanged.
One set of training rollouts was recorded with the visibility and recipe
features. The recipe gate, a gate with both visibility and recipe
features, and the original gate D were each fit on their own projection of
that data. The random gate is matched to the recipe gate's calibration
budget and has the learned gate's eligibility.

**The first two entries add almost nothing.** Gate D's task feature
already carries them. A sender has an eligible `add_onion` or `add_tomato`
conflict only when the teammate holds the other ingredient and could take
it to the same empty pot, so these conflicts are always mixing races. No
other task is ever one. `finish_filling` races are between two carriers of
the same ingredient, and there *recipe* is the only entry that adds
information (onion or tomato). Every bit of new information is
therefore in *mixed pot*, plus the onion/tomato split of `finish_filling`.
Mixed pots appear only at view range 1 and blind, at 1.8% and 1.9% of the
20,000 probed training decisions. At full and with the item hidden no
soup was mixed, so there the recipe gate is nearly identical to the
original gate.

**Run time.** More than 2 hours on 4 workers on a machine shared with
another long run (`python gate_recipe.py --workers 4`). See
[gate-recipe-results.json](gate-recipe-results.json).

![Messages and orders per episode against observation level, one line per gate, at message cost 0.1](figures/gate-recipe.png)

**Primary (a): recipe gate minus heuristic, at view range 1 and blind.**
Paired differences in completed orders per episode and adjusted reward,
as IQM with bootstrap 95% interval, and mean:

| Cost | View range 1, orders | Mean | Adjusted reward | Mean | Blind, orders | Mean | Adjusted reward | Mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | −0.48 (−0.58 to −0.40) | −0.64 | −9.60 (−11.60 to −8.00) | −12.80 | −0.52 (−0.64 to −0.43) | −0.71 | −10.48 (−12.72 to −8.56) | −14.20 |
| 0.10 | −0.51 (−0.62 to −0.43) | −0.71 | −3.60 (−5.84 to −1.87) | −7.19 | −0.54 (−0.64 to −0.44) | −0.72 | −4.48 (−6.63 to −2.62) | −7.82 |
| 0.25 | −0.54 (−0.67 to −0.46) | −0.79 | +6.62 (+4.09 to +8.50) | +2.59 | −0.52 (−0.63 to −0.42) | −0.75 | +6.35 (+4.02 to +8.35) | +2.59 |
| 0.50 | −0.52 (−0.63 to −0.44) | −0.75 | +27.02 (+24.63 to +29.16) | +23.89 | −0.58 (−0.71 to −0.49) | −0.83 | +23.83 (+21.26 to +26.06) | +20.66 |
| 0.75 | −0.56 (−0.68 to −0.47) | −0.76 | +47.17 (+44.56 to +49.65) | +45.14 | −0.76 (−0.91 to −0.62) | −1.01 | +41.75 (+38.74 to +44.58) | +39.05 |
| 1.00 | −0.56 (−0.72 to −0.48) | −0.79 | +67.50 (+64.30 to +70.41) | +66.13 | −0.96 (−1.12 to −0.80) | −1.16 | +60.78 (+57.56 to +63.94) | +58.65 |
| 1.50 | −0.50 (−0.62 to −0.42) | −0.82 | +112.97 (+109.72 to +116.04) | +110.25 | −1.01 (−1.17 to −0.85) | −1.20 | +104.49 (+101.03 to +107.99) | +103.57 |
| 2.00 | −0.58 (−0.73 to −0.50) | −0.89 | +155.97 (+151.91 to +159.76) | +154.15 | −1.00 (−1.17 to −0.85) | −1.22 | +151.39 (+147.57 to +155.05) | +149.63 |

**The recipe feature does not close the gap.** The recipe gate still
completes 0.48 to 0.58 fewer orders than the heuristic at view range 1
and 0.52 to 1.01 fewer at blind, and every interval is below zero. That is
the same 0.5 to 1.0 orders the visibility section found. The adjusted-reward
ordering is also unchanged: the heuristic is ahead at costs 0 and 0.10 and
the recipe gate from 0.25 on, because the heuristic pays for about 92
messages per episode.

**Primary (b): recipe gate minus matched random, orders** (IQM with 95%
interval, mean in brackets):

| Cost | Full | Item hidden | View range 1 | Blind |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | +0.00 (+0.00 to +0.00) [+0.00] | +0.41 (+0.36 to +0.48) [+0.49] | +0.09 (−0.00 to +0.19) [+0.09] | −0.03 (−0.13 to +0.06) [−0.06] |
| 0.10 | +0.00 (+0.00 to +0.00) [+0.00] | +0.44 (+0.39 to +0.51) [+0.52] | +0.17 (+0.07 to +0.26) [+0.13] | +0.05 (−0.03 to +0.15) [+0.02] |
| 0.25 | +0.00 (+0.00 to +0.00) [+0.00] | +0.49 (+0.41 to +0.53) [+0.50] | +0.23 (+0.11 to +0.32) [+0.14] | +0.23 (+0.13 to +0.32) [+0.13] |
| 0.50 | +0.00 (+0.00 to +0.00) [+0.00] | +0.58 (+0.52 to +0.63) [+0.58] | +0.38 (+0.29 to +0.48) [+0.33] | +0.29 (+0.18 to +0.38) [+0.18] |
| 0.75 | +0.00 (+0.00 to +0.00) [+0.00] | +0.64 (+0.57 to +0.70) [+0.57] | +0.44 (+0.34 to +0.54) [+0.40] | +0.27 (+0.13 to +0.40) [+0.16] |
| 1.00 | +0.00 (+0.00 to +0.00) [+0.00] | +0.64 (+0.57 to +0.71) [+0.53] | +0.50 (+0.36 to +0.60) [+0.43] | +0.15 (+0.01 to +0.29) [+0.09] |
| 1.50 | +0.00 (+0.00 to +0.00) [+0.00] | +0.59 (+0.50 to +0.69) [+0.47] | +0.63 (+0.52 to +0.72) [+0.46] | +0.17 (+0.04 to +0.33) [+0.13] |
| 2.00 | +0.00 (+0.00 to +0.00) [+0.00] | +0.56 (+0.47 to +0.66) [+0.45] | +0.57 (+0.43 to +0.66) [+0.41] | +0.25 (+0.11 to +0.38) [+0.18] |

The recipe gate beats budget-matched random sending at view range 1 from
cost 0.10 on (+0.17 to +0.63; at cost 0 the interval just reaches zero,
+0.09, −0.00 to +0.19), at blind from cost 0.25 on (+0.15 to +0.29), and
with the item hidden at every cost (+0.41 to +0.64). All of these survive
the Holm correction except blind at costs 1.0 and 1.5. At full it sends
nothing, like every other gate, so the difference is zero.

**Secondary: recipe gate minus original gate D, orders:**

| Cost | Full | Item hidden | View range 1 | Blind |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (+0.00 to +0.00) [+0.00] | +0.16 (+0.07 to +0.28) [+0.17] | +0.00 (−0.10 to +0.08) [+0.00] |
| 0.10 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (+0.00 to +0.00) [+0.00] | +0.10 (+0.01 to +0.23) [+0.13] | −0.04 (−0.13 to +0.06) [+0.01] |
| 0.25 | +0.00 (+0.00 to +0.00) [+0.00] | +0.01 (+0.00 to +0.02) [+0.01] | +0.26 (+0.12 to +0.39) [+0.20] | +0.02 (−0.08 to +0.12) [+0.04] |
| 0.50 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (+0.00 to +0.00) [+0.00] | +0.19 (+0.07 to +0.33) [+0.21] | +0.06 (−0.08 to +0.20) [+0.07] |
| 0.75 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (+0.00 to +0.00) [+0.00] | +0.24 (+0.10 to +0.36) [+0.25] | +0.02 (−0.16 to +0.19) [+0.05] |
| 1.00 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (−0.00 to +0.01) [+0.00] | +0.23 (+0.09 to +0.34) [+0.22] | −0.06 (−0.22 to +0.11) [−0.04] |
| 1.50 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (+0.00 to +0.00) [+0.00] | +0.30 (+0.17 to +0.43) [+0.22] | −0.06 (−0.22 to +0.10) [+0.00] |
| 2.00 | +0.00 (+0.00 to +0.00) [+0.00] | +0.00 (+0.00 to +0.00) [+0.00] | +0.36 (+0.20 to +0.48) [+0.27] | −0.02 (−0.18 to +0.13) [+0.00] |

At view range 1 the recipe gate completes 0.10 to 0.36 more orders than
the original features, and every interval is above zero. It also ruins
fewer soups there (0.72 to 1.00 per episode, IQM, against 1.12 to 1.36),
with about the same number of messages. At blind the two gates are within
noise of each other at every cost. With the item hidden and at full they
are nearly identical, as expected when no pot is ever mixed. We do not
know why the mixed-pot flag helps at view range 1 but not blind. Adding
the visibility flags as well cost orders at view range 1 (recipe minus
visibility-and-recipe, +0.08 to +0.21, with intervals above zero at every
cost but 2.00) and changed nothing at the other levels.

**Messages, orders and ruined soups per episode at view range 1 and
blind,** IQM with the mean in parentheses. Recipe is the recipe gate,
Original the original gate D and Vis.+recipe the gate with both feature
sets:

View range 1, messages:

| Cost | Recipe | Original | Vis.+recipe | Heuristic | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 24.94 (25.88) | 26.32 (27.12) | 20.39 (21.46) | 92.28 (92.48) | 26.09 (26.00) |
| 0.10 | 21.22 (22.33) | 22.29 (23.09) | 18.74 (19.68) | 92.28 (92.48) | 22.58 (22.46) |
| 0.25 | 18.06 (19.09) | 18.65 (19.41) | 16.75 (17.83) | 92.28 (92.48) | 19.14 (19.08) |
| 0.50 | 14.21 (14.85) | 14.21 (14.95) | 13.49 (14.09) | 92.28 (92.48) | 14.70 (14.72) |
| 0.75 | 11.62 (11.92) | 11.63 (12.04) | 11.68 (12.25) | 92.28 (92.48) | 11.98 (11.95) |
| 1.00 | 10.44 (10.55) | 10.29 (10.53) | 9.60 (9.91) | 92.28 (92.48) | 10.61 (10.54) |
| 1.50 | 7.94 (7.99) | 7.86 (7.86) | 8.10 (8.07) | 92.28 (92.48) | 8.02 (8.03) |
| 2.00 | 6.36 (6.46) | 6.48 (6.66) | 6.84 (6.88) | 92.28 (92.48) | 6.56 (6.54) |

View range 1, orders:

| Cost | Recipe | Original | Vis.+recipe | Heuristic | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 13.53 (13.51) | 13.38 (13.34) | 13.38 (13.32) | 14.01 (14.15) | 13.44 (13.42) |
| 0.10 | 13.50 (13.44) | 13.40 (13.31) | 13.37 (13.29) | 14.01 (14.15) | 13.33 (13.31) |
| 0.25 | 13.48 (13.36) | 13.22 (13.16) | 13.36 (13.27) | 14.01 (14.15) | 13.24 (13.22) |
| 0.50 | 13.49 (13.40) | 13.30 (13.19) | 13.37 (13.28) | 14.01 (14.15) | 13.11 (13.07) |
| 0.75 | 13.45 (13.39) | 13.22 (13.14) | 13.35 (13.25) | 14.01 (14.15) | 13.01 (12.99) |
| 1.00 | 13.45 (13.36) | 13.22 (13.14) | 13.33 (13.23) | 14.01 (14.15) | 12.95 (12.93) |
| 1.50 | 13.51 (13.33) | 13.21 (13.11) | 13.30 (13.19) | 14.01 (14.15) | 12.88 (12.86) |
| 2.00 | 13.43 (13.26) | 13.07 (12.98) | 13.35 (13.19) | 14.01 (14.15) | 12.86 (12.84) |

View range 1, ruined soups:

| Cost | Recipe | Original | Vis.+recipe | Heuristic | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.76 (0.99) | 1.12 (1.23) | 1.05 (1.15) | 0.00 (0.00) | 0.57 (0.61) |
| 0.10 | 0.72 (0.96) | 1.16 (1.28) | 1.04 (1.17) | 0.00 (0.00) | 0.64 (0.68) |
| 0.25 | 0.78 (0.99) | 1.36 (1.42) | 1.04 (1.18) | 0.00 (0.00) | 0.69 (0.73) |
| 0.50 | 0.94 (1.13) | 1.34 (1.41) | 1.16 (1.27) | 0.00 (0.00) | 0.74 (0.80) |
| 0.75 | 0.95 (1.11) | 1.36 (1.46) | 1.21 (1.30) | 0.00 (0.00) | 0.76 (0.82) |
| 1.00 | 1.00 (1.14) | 1.34 (1.45) | 1.28 (1.33) | 0.00 (0.00) | 0.78 (0.85) |
| 1.50 | 0.86 (1.08) | 1.26 (1.38) | 1.21 (1.31) | 0.00 (0.00) | 0.78 (0.86) |
| 2.00 | 0.79 (1.01) | 1.23 (1.37) | 1.05 (1.20) | 0.00 (0.00) | 0.75 (0.84) |

Blind, messages:

| Cost | Recipe | Original | Vis.+recipe | Heuristic | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 30.48 (31.49) | 31.89 (32.92) | 30.48 (31.49) | 92.85 (93.13) | 31.96 (31.89) |
| 0.10 | 26.19 (27.36) | 27.89 (28.79) | 26.19 (27.36) | 92.85 (93.13) | 27.67 (27.58) |
| 0.25 | 22.04 (22.78) | 23.96 (24.80) | 22.04 (22.78) | 92.85 (93.13) | 23.10 (23.00) |
| 0.50 | 17.74 (18.52) | 19.18 (19.96) | 17.74 (18.52) | 92.85 (93.13) | 18.70 (18.72) |
| 0.75 | 13.75 (14.18) | 15.04 (15.64) | 13.75 (14.18) | 92.85 (93.13) | 14.32 (14.30) |
| 1.00 | 11.01 (11.24) | 11.14 (11.51) | 11.01 (11.24) | 92.85 (93.13) | 11.49 (11.45) |
| 1.50 | 7.94 (8.11) | 7.78 (7.99) | 7.94 (8.11) | 92.85 (93.13) | 8.24 (8.26) |
| 2.00 | 6.00 (6.09) | 5.73 (5.86) | 6.00 (6.09) | 92.85 (93.13) | 6.11 (6.14) |

Blind, orders:

| Cost | Recipe | Original | Vis.+recipe | Heuristic | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 13.52 (13.46) | 13.52 (13.46) | 13.52 (13.46) | 14.04 (14.17) | 13.55 (13.52) |
| 0.10 | 13.50 (13.45) | 13.54 (13.43) | 13.50 (13.45) | 14.04 (14.17) | 13.45 (13.43) |
| 0.25 | 13.52 (13.42) | 13.50 (13.37) | 13.52 (13.42) | 14.04 (14.17) | 13.29 (13.29) |
| 0.50 | 13.46 (13.34) | 13.39 (13.27) | 13.46 (13.34) | 14.04 (14.17) | 13.17 (13.15) |
| 0.75 | 13.28 (13.16) | 13.26 (13.11) | 13.28 (13.16) | 14.04 (14.17) | 13.01 (13.00) |
| 1.00 | 13.08 (13.01) | 13.14 (13.04) | 13.08 (13.01) | 14.04 (14.17) | 12.93 (12.91) |
| 1.50 | 13.03 (12.97) | 13.08 (12.97) | 13.03 (12.97) | 14.04 (14.17) | 12.85 (12.84) |
| 2.00 | 13.04 (12.95) | 13.06 (12.95) | 13.04 (12.95) | 14.04 (14.17) | 12.79 (12.77) |

Blind, ruined soups:

| Cost | Recipe | Original | Vis.+recipe | Heuristic | Random |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.90 (1.07) | 0.89 (1.11) | 0.90 (1.07) | 0.00 (0.00) | 0.40 (0.43) |
| 0.10 | 0.84 (1.03) | 0.96 (1.14) | 0.84 (1.03) | 0.00 (0.00) | 0.47 (0.51) |
| 0.25 | 0.77 (1.00) | 0.90 (1.13) | 0.77 (1.00) | 0.00 (0.00) | 0.54 (0.58) |
| 0.50 | 0.77 (0.99) | 0.93 (1.11) | 0.77 (0.99) | 0.00 (0.00) | 0.64 (0.67) |
| 0.75 | 1.09 (1.18) | 1.04 (1.20) | 1.09 (1.18) | 0.00 (0.00) | 0.69 (0.73) |
| 1.00 | 1.21 (1.27) | 1.10 (1.21) | 1.21 (1.27) | 0.00 (0.00) | 0.71 (0.76) |
| 1.50 | 1.06 (1.19) | 1.00 (1.15) | 1.06 (1.19) | 0.00 (0.00) | 0.70 (0.76) |
| 2.00 | 0.80 (1.02) | 0.88 (1.07) | 0.80 (1.02) | 0.00 (0.00) | 0.65 (0.73) |

**Why the gap remains.** Most of it is ruined soups. The heuristic ruins
none, and every learned gate still ruins 0.7 to 1.4 per episode (IQM), more than
watching (0.42 at view range 1, 0.26 blind, IQM) or the matched random
gate. The gap is there even at cost 0, where messages are free. At cost 0
the recipe gate sends 25 messages at view range 1 and 30 blind, against
the heuristic's 92, so the missing messages are not a matter of message
price. Missing features cannot be the whole explanation either, because
the task feature already marks every mixing race. Our reading points at
how the table is fit:

- The gate sends only when Q(send) is strictly above Q(silent). Ties and
  unseen states stay silent, so a state whose estimated benefit is near
  zero is never sent.
- Each probe flips one decision. The value of one message at a mixing race
  shows up only through the bootstrap. In 111 paired replays at
  `add_onion`/`add_tomato` conflicts (view range 1, training seeds
  1000–1039, exploration rate 0.5; a diagnostic script that is not
  committed), the reward up to the next eligible decision was identical
  on both branches in every pair. The full-episode reward was 3.96 higher
  on the send branch on average. The next decision came after 4 to 5
  ticks, and 58% of the pairs reached the same successor features on
  both branches. The value of a message therefore has to pass through
  Q at successor states that mostly cannot see what the message changed.
  The mixed-pot flag lets some of the damage be seen, which may be why it
  helps at view range 1.
- The extra entries spread the 20,000 probes over more states, which
  raises the number of bootstraps that hit an unseen successor and fall
  back to the baseline: 19,669 against 10,734 at view range 1, and 16,969
  against 10,662 blind.

This is an interpretation, not a tested cause. Testing it would mean
fitting with multi-step or full-episode returns at mixing races, or
breaking ties toward sending at eligible mixing races.

**Recommendation.** The recipe feature is a modest, real improvement at
view range 1 (up to +0.36 orders over the original features and +0.63
over matched random). It does not close the gap to the heuristic at view
range 1 or blind, and it does nothing measurable at blind. The earlier
claim that gate D "cannot tell a mixing race from other conflicts" was
wrong: its task feature already marks every mixing race in this kitchen.
The remaining gap looks like a problem with how the table is fit, not
with its features.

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
`p`), the matched random gate's rate is calibrated on seeds 100–199 (its
target is the gate's held-out message count; see [Checks](#checks)), and every
condition is scored on the held-out seeds 2000–2499. Gate E is fit on the
same replays at every cost and leak rate, with its own matched random gate
(see [Gate E under eavesdropping](#gate-e-under-eavesdropping)). Adding it
left every gate D number in both results files unchanged.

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
rates took 30 minutes. With Gate E, each decision scope took about 3.2
hours on 3 workers while other runs shared the machine.

![Own orders and messages against the leak rate, one line per gate](figures/versus-leak-sweep.png)

Shaded bands are bootstrap 95% intervals for each gate's IQM. The purple
line is Gate E; the gray one is gate D's matched random gate. The per-tick
fit's figure is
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
orders at five of the twelve cells with `p` below 1, for example +0.26
(+0.07 to +0.40) at `p = 0` and cost 0, and own adjusted reward at five,
up to +5.71 (+2.19 to +9.57). None of these orders gains survives the
Holm correction (see [Primary tests for the new
designs](#primary-tests-for-the-new-designs)). The per-tick gate beat its
random gate nowhere. At `p = 1` no learned − random interval excludes zero. At
`p = 1` the opponent steals an IQM of 1.37 to 1.98 soups per episode from
the learned gate, depending on the cost, against 2.24 from the heuristic
(not a paired comparison).

The per-announcement results are in
[versus-learned-results.json](versus-learned-results.json). The per-tick
fit's are in
[versus-learned-per-tick-results.json](versus-learned-per-tick-results.json)
and are reproduced by `versus_learned.py --decision tick`.

### Gate E under eavesdropping

Gate E uses its original inputs here (the 2v2 kitchen is onion-only and
nobody watches), fit on the same paired replays and charged for messages the
same way as gate D. Both decision scopes apply to it. The fit converged at
every cost and leak rate.

**Gate E is the only gate that stops talking when it is overheard, and only
at cost 0.50.** There its IQM messages fall from 24.97 at `p = 0` to 3.32 at
`p = 1` (−21.64, −22.48 to −20.80), and the opponent steals an IQM of 0.03
soups per episode from it at `p = 1`, against 1.37 from gate D and
2.24 from the heuristic. At costs 0
to 0.25 its messages do not fall with `p` (paired `p = 1` − `p = 0`: +1.05,
−0.76, −0.75, all intervals across zero). The per-tick Gate E sends under 4
messages per episode at cost 0.50 at every `p`, so it has no room to cut.

At `p = 1`, own orders, paired IQM differences with bootstrap 95% intervals
and the mean difference in parentheses, per-announcement fit:

| Cost | Gate E − heuristic | Gate E − its random | Gate E − silent | Gate E − gate D | Gate E messages |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | +0.14 (−0.04 to +0.30) (+0.15) | +0.16 (+0.00 to +0.32) (+0.19) | +0.32 (+0.10 to +0.57) (+0.39) | +0.11 (−0.14 to +0.35) (+0.03) | 52.86 |
| 0.10 | +0.24 (+0.01 to +0.45) (+0.21) | +0.28 (+0.09 to +0.48) (+0.25) | +0.42 (+0.18 to +0.69) (+0.45) | +0.21 (−0.04 to +0.48) (+0.16) | 47.26 |
| 0.25 | −0.05 (−0.28 to +0.15) (−0.10) | +0.05 (−0.10 to +0.21) (−0.00) | +0.13 (−0.08 to +0.34) (+0.13) | +0.04 (−0.18 to +0.23) (−0.08) | 37.08 |
| 0.50 | −0.25 (−0.51 to −0.04) (−0.32) | −0.01 (−0.18 to +0.17) (−0.05) | −0.07 (−0.26 to +0.13) (−0.09) | −0.17 (−0.38 to +0.02) (−0.25) | 3.32 |

**At cost 0.50 that silence costs soups.** Gate E delivers 0.25 fewer own
orders than the heuristic at `p = 1` (interval −0.51 to −0.04) and no more
than silence, while gate D matches the heuristic. Gate E's own adjusted
reward still leads the heuristic by +20.94 (+15.76 to +25.77), against
gate D's +16.09, because it pays for 3.32 messages instead of 20.42. At
cost 0.10 Gate E beats the heuristic on orders at `p = 1` (+0.24, +0.01 to
+0.45), the only cost where a learned gate does.

**Against its matched random gate** Gate E gains own orders at six of the
twelve cells with `p` below 1 per announcement and five per tick, against
five for the per-announcement gate D and none for the per-tick gate D.
After the Holm correction one of Gate E's per-announcement gains survives
and two of its per-tick gains, so in 2v2 neither gate clearly picks which
messages to send. Against
gate D directly it is within noise at most cells. Per announcement it is
ahead on orders at two cells and behind at one (`p = 0.25`, cost 0.50:
−0.48, −0.72 to −0.25). Per tick it is ahead at five and never behind.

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
| [`pilot.py`](pilot.py) | Scripted controller (including counter handoffs), the silent, always-send and heuristic gates, the opt-in watching receiver with its observation levels and private choices, and the episode loop. Runs the silent vs always-send pilot. |
| [`learned.py`](learned.py) | Paired replay and the finite-horizon Q fit for the learned gate. |
| [`experiments.py`](experiments.py) | Random baselines and their calibration, IQM and bootstrap statistics, the heuristic and cost-sweep experiments, the learned gate's checks, the two-recipe go/no-go check, the custom-kitchen cost sweep the hidden-intent go/no-go check and the observability go/no-go check. |
| [`diagnostics.py`](diagnostics.py) | Counts agent decisions frozen holding a dish or an onion, and deliveries by agent, for silent and the heuristic. |
| [`controller_variants.py`](controller_variants.py) | Reruns the baselines with each combination of the `set_down` and `fetch_limit` controller options. |
| [`route_around.py`](route_around.py) | Reruns the baselines with the `route_around` controller option off and on. |
| [`primary.py`](primary.py) | The primary tests: each fitted gate against its matched random gate, one Holm-corrected family per design (`--design`). |
| [`metrics.py`](metrics.py) | Orders completed by condition and cost, paired differences, win/tie/loss, and the orders-against-messages figure. |
| [`layouts/two_recipe.layout`](layouts/two_recipe.layout) | The two-recipe kitchen, loaded with `pilot.load_layout`. |
| [`layouts/one_recipe.layout`](layouts/one_recipe.layout) | One-recipe control with the two-recipe kitchen's geometry. |
| [`test_two_recipe.py`](test_two_recipe.py) | Tests for the custom kitchens, recipe conflicts, the heuristic's mixing rule, ruined-soup counts, per-seed start tiles, the go/no-go rule and the kitchen sweep. |
| [`plots.py`](plots.py) | Draws the cost-sweep, blocked-move, duplicate-commitment and message figures from `learned-results.json`, the custom-kitchen benefit figure from `kitchen-sweep-results.json` and the gate D visibility and recipe figures from `gate-visibility-results.json` and `gate-recipe-results.json`. |
| [`gate_visibility.py`](gate_visibility.py) | Refits gate D at each observation level and message cost, with and without visibility features, and compares it with watching, always-send, the heuristic and a matched random gate. |
| [`test_gate_visibility.py`](test_gate_visibility.py) | Tests that the visibility features are off by default, read only what the sender knows, keep eligibility, and project back to the original probes. |
| [`gate_recipe.py`](gate_recipe.py) | Refits gate D at each observation level and message cost with the recipe features, with visibility and recipe features, and with the original features, and compares them with watching, always-send, the heuristic and a matched random gate. |
| [`test_gate_recipe.py`](test_gate_recipe.py) | Tests that the recipe features are off by default, flag mixing races and mixed pots on hand-built two-recipe states, read only what the sender knows, keep eligibility, and project back to the original probes. |
| [`versus.py`](versus.py) | 2v2 eavesdropping: the four-player episode loop, leaks and the opponent's snipe rule. |
| [`test_versus.py`](test_versus.py) | Unit tests for the snipe rule, collision handling, contested pots and leak pairing. |
| [`versus_learned.py`](versus_learned.py) | Refits the learned gate per message cost and leak rate in the 2v2 kitchen and scores every gate. |
| [`versus_plots.py`](versus_plots.py) | Draws own orders and messages against the leak rate from `versus-learned-results.json`. |
| [`test_versus_learned.py`](test_versus_learned.py) | Tests for 2v2 replays: team A's reward, per-announcement decisions and probes, per-message cost in the Q targets, and that replay collection does not depend on the worker pool. |
| [`test_learned.py`](test_learned.py) | Unit tests for the Q targets, the eligibility rules, budget matching, the statistics, the primary test and `route_around`. |
| [`viewer.py`](viewer.py) | Local web page that plays two send policies side by side, with tunable cost and seed. |
| [`test_watching.py`](test_watching.py) | Tests for the watching receiver, the difference-in-differences statistic and the hidden-intent GO rule. |
| [`test_observability.py`](test_observability.py) | Tests that each observation level reads only what it allows, that a message replaces every level, the conflict-tick counts, and the observability statistics and GO rule. |
| [`test_private_choice.py`](test_private_choice.py) | Tests that private choices are random, kept, redrawn when unavailable, keyed by seed, agent and draw count, and independent of the gate. |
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
.venv/bin/python primary.py --markdown
.venv/bin/python primary.py --design all --output /tmp/overcooked-primary.json
cmp primary-results.json /tmp/overcooked-primary.json
.venv/bin/python metrics.py --markdown
.venv/bin/python diagnostics.py --output /tmp/overcooked-diagnostics.json
cmp diagnostics-results.json /tmp/overcooked-diagnostics.json
.venv/bin/python controller_variants.py --output /tmp/overcooked-variants.json
cmp controller-variants-results.json /tmp/overcooked-variants.json
.venv/bin/python route_around.py --workers 2 --output /tmp/overcooked-route-around.json
cmp route-around-results.json /tmp/overcooked-route-around.json
.venv/bin/python experiments.py two-recipe --output /tmp/overcooked-two-recipe.json
cmp two-recipe-results.json /tmp/overcooked-two-recipe.json
.venv/bin/python experiments.py kitchen-sweep --workers 8 --costs 0 0.1 0.25 0.5 0.75 1 1.5 2 --output /tmp/overcooked-kitchens.json
cmp kitchen-sweep-results.json /tmp/overcooked-kitchens.json
.venv/bin/python plots.py --figure kitchen-benefit --results kitchen-sweep-results.json --output figures/kitchen-benefit.png
.venv/bin/python gate_visibility.py --workers 6 --output /tmp/overcooked-gate-visibility.json
cmp gate-visibility-results.json /tmp/overcooked-gate-visibility.json
.venv/bin/python plots.py --figure gate-visibility --results gate-visibility-results.json --output figures/gate-visibility.png
.venv/bin/python gate_recipe.py --workers 4 --output /tmp/overcooked-gate-recipe.json
cmp gate-recipe-results.json /tmp/overcooked-gate-recipe.json
.venv/bin/python plots.py --figure gate-recipe --results gate-recipe-results.json --output figures/gate-recipe.png
.venv/bin/python experiments.py hidden-intent --output /tmp/overcooked-hidden-intent.json
cmp hidden-intent-results.json /tmp/overcooked-hidden-intent.json
.venv/bin/python experiments.py observability --output /tmp/overcooked-observability.json
cmp observability-results.json /tmp/overcooked-observability.json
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
comparison takes about 25 minutes, the route-around comparison about 4
minutes with `--workers 2`, the primary test about 2 minutes (every family
with `--design all` about 9 minutes), the
two-recipe check about 3.5 minutes, the kitchen sweep about 21 minutes with
8 workers, the hidden-intent check about 4 minutes, the observability check
about 10 minutes, the gate D visibility sweep about 1 hour with 6 workers,
and the rest a few minutes each. The versus run takes about a minute with
`--workers 3`, and each 2v2 learned sweep about 30 minutes with
`--workers 7`.

[`pilot-results.json`](pilot-results.json) contains both conditions' metrics
for each seed and one controlled trace per map.

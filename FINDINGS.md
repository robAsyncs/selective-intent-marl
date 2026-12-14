# Findings after the check-in

This note summarizes the work done after the check-in, organized by the four
points of feedback: (1) find metrics that show the benefit of communication
more clearly, (2) build harder tasks or custom environments, (3) try 2v2,
and (4) report a metric we do not directly manipulate, such as orders
completed. The README has the full tables, run commands and design notes.
Every number here is from the held-out seeds 2000–2499, which nothing was
tuned on. Unless stated otherwise, values are IQMs per episode with paired
bootstrap 95% intervals (2000 resamples).

## The hypothesis, and how it changed

We started from: *explicit messages help most when a teammate's intent
cannot be inferred by watching.* In the original kitchens what an agent
holds gives away most of its plan, so we built kitchens where it does not.

**The first test was framed wrong.** In a two-recipe kitchen (onions on one
side, tomatoes on the other, two shared pots, and a mixed pot ruins the
soup), always-send gained +29.36 over silence, but it gained just as much
(+29.92) in a one-recipe control with the same geometry. The reason was in
the baseline, not the kitchen: our silent agents were *blind*. They planned
as if the teammate were absent and inferred nothing. So "silent versus
always-send" compared talking against not looking. We checked that the code
was correct and that this, not a bug, explained the result.

**The fix: compare messages against watching.** We added a watching
receiver that predicts its teammate's intent from what it can see, with the
same public rule the agents use to plan. With full view, watching recovers
the whole benefit of messages: always-send − watching is −0.08 (−1.20 to
+1.04) in the two-recipe kitchen. **A message is only worth what the
receiver cannot already see.**

**Hidden choices alone did not create a need to talk (NO-GO).** We made
each agent's pot and ingredient choices private random draws, so watching
cannot predict them. Messages then did *worse* than watching (always-send −
watching −12.40; difference-in-differences against the one-recipe kitchen
−11.12). Exact announcements of random choices made the receiver switch
ingredients and collide, while watching alone already avoided mixing.

**Limiting what the receiver sees does (GO).** We then controlled
observability directly. The value of messages rises as the watcher sees
less:

| What the receiver sees | Conflicts watching misses | Always-send − watching |
| --- | ---: | ---: |
| Everything | 0% | −0.08 (−1.20 to +1.04) |
| Position, not the held item | 58% | +17.52 (+14.56 to +20.64) |
| The teammate only when adjacent | 80% | +27.84 (+24.96 to +30.72) |
| Nothing (blind) | 100% | +29.36 (+26.88 to +31.60) |

The one-recipe kitchen shows the same pattern, so the effect comes from
observability, not from the recipe rule. View range 1 was chosen on
calibration seeds 100–199, where the gains were visible; we disclose that.

## Feedback point 1: a clearer benefit of communication

The dose-response above is the clearest evidence in the project: the same
messages are worth nothing when the receiver can see, and about 29 reward
(1.5 orders) per episode when it cannot.

The learned gate (gate D, a finite-horizon Q table fit from paired replays)
reproduces this without being told about it. Refit at each observation
level, it sends **no messages** at full view at every cost, and sends more
as the receiver sees less (at cost 0.10: 12.8 messages with the item hidden,
19.6 adjacent-only, 27.9 blind). With the held item hidden it beats a
budget-matched random gate by +0.41 to +0.64 orders at every cost, and up to
cost 1.0 shows no detectable loss of orders against the always-send
heuristic (IQM differences −0.02 to −0.03, intervals reaching zero; mean
differences −0.05 to −0.25) with 4–14 messages instead of about 91. At
adjacent-only view it beats matched random sending from cost 0.50 on (+0.21
to +0.34 orders), but only costs 1.0 and 1.5 survive the Holm correction
below.

Two limits:

- At adjacent-only view and blind, gate D completes 0.5–1.0 fewer orders
  than the heuristic, which sends about 92 messages. Most of the gap is
  ruined soups: the learned gate ruins 0.7–1.4 per episode, the heuristic
  none. We first blamed the features, but the task feature already marks
  mixing races. Adding the recipe and a mixed-pot flag helped at
  adjacent-only view (+0.10 to +0.36 orders over the original gate D, and
  +0.17 to +0.63 over matched random sending from cost 0.10), changed
  nothing when blind, and did not close the gap: recipe gate − heuristic
  stays −0.48 to −0.58 at adjacent-only view and −0.52 to −1.01 blind. The
  gap remains even when messages are free. Our interpretation, which we
  have not tested directly, is that it lies mainly in the table fit, not
  the features. Each probe flips one decision, the reward up to the next
  decision rarely differs between the two branches, and ties stay silent,
  so the gate under-sends where messages prevent mixing. Gate E, fit on
  the same probes by fitted Q-iteration, is consistent with this: with the
  recipe and visibility inputs it ruins no soups at adjacent-only view up
  to cost 1.0 and shows no detectable loss of orders against the
  heuristic up to cost 0.50 (see
  Gate E below).
- Adding visibility flags to its features changed nothing measurable. We do
  not claim them as a contribution.

## Feedback point 2: harder tasks and custom kitchens

Custom kitchens: `layouts/two_recipe.layout` and its one-recipe control,
with per-seed random start tiles, ruined-soup and wasted-ingredient counts,
and a controller that fetches tomatoes, avoids mixing and starts mixed pots
so a pot is never blocked. The design went through three go/no-go checks:
the first framing (negative, explained above), hidden intent (NO-GO) and
controlled observability (GO).

## Feedback point 3: 2v2

`versus.py` puts two teams of two in one kitchen with shared pots. Team B
overhears each of team A's messages with probability `p` and snipes
announced soups.

- Full eavesdropping wipes out the benefit of talking. Always-send at `p` = 1
  − `p` = 0 is −13.92 (−18.00 to −9.60) own reward, against a benefit of
  talking of +14.72. With every message overheard, always-send is within
  noise of silence.
- The learned gate, refit per leak rate with one decision per announcement,
  sends fewer messages at `p` = 1 than at `p` = 0, is within noise of the
  heuristic's own orders at `p` = 1 (−0.08, −0.34 to +0.13, at cost 0.50), and leads it in own adjusted reward by +16.09
  (+10.76 to +20.85) at cost 0.50 with 20.4 messages instead of 57.8. The
  effect on messages is real but small.
- Gate E responds to overhearing much more, but only at cost 0.50: its
  messages fall from 25.0 at `p` = 0 to 3.3 at `p` = 1, and the opponent
  steals 0.03 soups per episode from it instead of 1.37 from gate D. That
  silence costs orders (−0.25, −0.51 to −0.04, against the heuristic), but
  its own adjusted reward leads the heuristic by +20.94 (+15.76 to +25.77).
  At lower costs its messages do not fall with `p`.

## Feedback point 4: a metric we do not manipulate

Every new experiment reports **orders completed** alongside adjusted reward,
because adjusted reward subtracts a message cost we choose. The primary
comparisons for the learned gates above are in orders. The main branch adds
the same measure for the original kitchens (`metrics.py`,
`orders-results.json`) and a Holm-corrected primary test of each learned
gate against its matched random gate (`primary.py`).

Every new design now has its own Holm-corrected family too: each fitted
gate against its matched random gate, in completed orders, at every setting
and cost (`primary.py --design all`, `primary-results.json`).

| Design | Tests | Survive Holm |
| --- | ---: | ---: |
| Custom kitchens | 32 | 19 |
| Observation levels | 64 | 24 |
| Gate D with a recipe feature | 32 | 19 |
| 2v2, per announcement | 32 | 1 |
| 2v2, per tick | 32 | 2 |

The single-team results mostly hold. Gate D survives at every cost with
the item hidden and in the one-recipe control, the recipe gate at
adjacent-only view from cost 0.10, and Gate E from cost 0.10 to 1.0 in the
two-recipe kitchen and at adjacent-only view and blind. Gate D's smaller
leads in the two-recipe kitchen and at adjacent-only view mostly do not
survive, nor do Gate E's cost-0 leads at adjacent-only view and blind (+0.11
and +0.09). Blind and the two-recipe kitchen are the same episodes, and
Gate E's cost-0 lead there survives in the smaller kitchen family (Holm p
0.022) but not in the observation-level family (0.064): a borderline
result. In 2v2 almost nothing survives (only Gate E, at three cells), so there
the learned gates learned how much to send rather than which messages.

## Gate E

Gate E (approximate Q-learning with a linear model, `fit_linear_send_policy`)
is reported on the five original kitchens, where it matches or beats the
heuristic in adjusted reward at every cost (in orders it matches the
heuristic on the shared kitchens with fewer messages, but does not exceed
it). It now also runs on every new design, on the same probes as gate D and
with its own matched random gate. In the two-recipe kitchen its inputs add
the tomato tasks, the recipe, and the mixing-race and mixed-pot flags; with
a watching receiver, the three visibility flags. Gate D's results did not
change.

- **Where messages are cheap, Gate E closes gate D's gap to the
  heuristic.** At adjacent-only view, for costs 0 to 0.50, it shows no
  detectable loss of orders against the heuristic (+0.09 at cost 0, with
  an interval above zero; within noise from 0.10 to 0.50) with 9 to 60
  messages per episode instead of 92, it ruins no soups (watching ruins 0.63, gate D 1.2 to 1.4), and it
  completes 0.67 to 0.77 more orders than gate D. It beats its matched
  random gate at every cost up to 1.0 (from 0.10 after the Holm
  correction). It is silent at full view, like
  gate D.
- **Where messages are dear, it stops too early.** In the one-recipe
  control from cost 0.50, and with the item hidden from cost 0.50, it sends
  nothing, while gate D keeps sending 4 to 15 messages and completes 0.7 to
  1.3 more orders. Messages were still worth their cost there, so the
  linear value misses the few states where one message pays, which the
  table finds.
- **In 2v2** it is within noise of gate D at most cells and beats its
  matched random gate at six of the twelve cells with `p` below 1 per
  announcement and five per tick, but only one and two of those survive
  the Holm correction.

## What we would claim

1. Intent messages help in proportion to what the receiver cannot observe.
   With full observation a watching teammate gets the whole benefit without
   any messages.
2. A learned send gate discovers this on its own: it goes silent when the
   receiver can see, and spends its messages where it cannot. In the
   single-team kitchens it beats random sending at the same budget in most
   settings after a Holm correction (gate D with the item hidden and in the
   one-recipe control, Gate E from cost 0.10 to 1.0 in the two-recipe
   kitchen and at adjacent-only view).
3. When messages can be overheard by an opponent, their value can vanish,
   and a learned gate adapts by sending less: modestly for gate D, and
   sharply for Gate E at the highest cost, at some cost in orders. It
   adapts the amount, not the choice: against random sending at the same
   budget almost no 2v2 comparison survives the Holm correction.
4. A linear Q gate with mixing and visibility inputs shows no detectable
   loss of orders against the always-send heuristic at adjacent-only view,
   with a tenth to two thirds of its messages, up to cost 0.50.

And what we would not claim: that hiding intent alone creates a need to
talk (it did not), that the visibility features help gate D (they did
not), that either learned gate dominates the other (Gate E wins where
messages are cheap and mixing matters, gate D where messages are dear), or
that a learned gate matches the heuristic's orders at high message costs
(neither does), or that a learned gate picks which messages to hide from
an eavesdropper (only three of 64 2v2 comparisons with random survive the
Holm correction).

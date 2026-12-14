# Findings: evosearch r1 vs r2 (put_the_bowl_on_the_stove)

Status 29 Sep 2026. Raw numbers and incidents are in `EXPERIMENT.md` ("Results so far"); this file is the
interpretation. Archives: `~/aspire_vla/archive/evosearch_r{1,2}_*`, extracted in `~/aspire_vla/inspect/outputs/`.

## Setup (identical for both)
- Task `libero_goal_swap / put_the_bowl_on_the_stove`, start = fix-loop `fix_code.py` (held-out 2/50, 4%).
- 8 candidates per round x 15 fixed dev seeds (51-65), stop at >=80% dev or 5 rounds, Sonnet 5.
- Held-out: seeds 1-50, one Stage 2 run of the final code.
- Only difference: r1 parents were chosen by the agent (deviated from strict top-3 on ties);
  r2 parents came from `select_parents.py --rule top3`.

## Results
| | r1 | r2 |
|---|---|---|
| Best dev per round | 13 -> 73 -> 93% | 20 -> 47 -> 47 -> 53 -> 67% |
| Mean dev per round | 5 -> 32 -> 64% | 8 -> 20 -> 25 -> 38 -> 53% |
| Reached 80% dev | yes, round 3 | no (5-round cap) |
| Held-out 1-50 | **49/50 (98%)** | **19/50 (38%)** |
| Dev -> held-out gap | 93 -> 98% (+5) | 67 -> 38% (-29) |
| Time | 5h40m | 7h38m |
| Calls / output / cache-read | 244 / 122k / 29.9M | 222 / 73k / 43.5M |

## Findings

### F1. Same method, same start, same seeds: 60 pp apart
One repetition of evosearch says little about evosearch in general. The gap is far bigger than the ~+-10 pp
difference noise we planned for from held-out sampling alone; most of the variance comes from the search
itself.

### F2. Two causes, roughly half each: the arm stops short, and something else
Measured from `trace.json`: end-effector z in the first observation after the final `open_gripper`,
minus the last `solve_ik` target z. **Correction (29 Sep):** an earlier version of this section said
the gripper opened "11-27 cm too high". The ~12 cm cases are a constant frame offset
(`robot_cartesian_pos` vs world-frame IK targets): every candidate in both runs, including r1's
93% winner, shows +11-13 cm. Only the ~+26 cm cases really stopped short (~14 cm above target).

| Held-out (50 seeds) | r1 | r2 |
|---|---|---|
| Arm stopped ~14 cm short | 2 (both still passed) | 21 (17 failed) |
| Reached release height but failed | 1 | 14 |
| Total failed | 1 | 31 |

So r2 has two problems: the stop-short (fixed in r1 by 3 transport repeats + a halfway point) and a
second failure with the arm at the right height (unknown yet; r2 grasp design and/or wrist-camera
check are suspects; r1's grasp design doesn't show it). r2 also had 2 seeds where no grasp was
confirmed (29, 45). Needs videos to name the second cause.

The winners differ in both places:

| Part | r1 winner (iter_02/F) | r2 winner (iter_04/F) |
|---|---|---|
| Transport repeats per waypoint | 3 | 2 |
| Descent to stove | 2 legs (halfway waypoint) | 1 leg |
| Grasp | top-down; toward-base -> +90 deg -> GraspNet | 6 deg tilt; toward-base -> +180 -> +90 deg |
| Grasp check | side camera: did the bowl move >= 5 cm? | wrist camera: bowl in view + gripper not fully open |
| Perception | same `localize_object` | same |

r1 found the "repeats=3 + staged descent" fix in iter_01/iter_02. r2 never did, and its last round
went the other way: iter_04/F cut repeats 3 -> 2 on a (wrong) episode-step-budget theory.
The swap test below separates the two halves.

### F3. Dev score overestimated r2 by 29 pp
10/15 on dev vs 19/50 held-out. The stop-short failure is seed-dependent (where the bowl and stove
are): 5/15 dev trials vs 21/50 held-out, and 2 of the 5 dev ones still passed. With 15 dev seeds, a round's best candidate is also
the max of 8 noisy estimates, so it's biased upward. r1 did not show this gap.

### F4. The evaluation is deterministic per (code, seed)
The iter_04 eval was killed at 66/120 and re-run: all 66 overlapping trials gave identical results.
This contradicts the fix-loop note "GraspNet is stochastic" (r2's winner doesn't call GraspNet, so
that may still hold for GraspNet-based code). Consequence: dev-seed noise is seed sampling, not replay
noise; re-running the same candidate doesn't help, more/different seeds do.

### F5. Parent selection barely shapes the next round
Children with a single parent: r1 3/8, 6/8; r2 6/8, 2/8, 6/8, 7/8. In r2 iter_04, 8/8 children
descend from iter_03/B and only one also uses D. The agent mostly mutates the round's best, so
"which 3 parents" changes little of what is written, whichever rule picks them. This directly limits
how much a disagreement rule *can* change outcomes (see implications).

### F6. What each search discovered (process)
- r1: iter_00 failures split across mechanisms -> iter_01 combined 3 grasp mechanisms as fallbacks
  (G, 73%) -> iter_02 added transport convergence fixes (F, 93%).
- r2: iter_01 refined one near-rim grasp (H, 47%) -> iter_02-03 tuned tilt, inset, wrist check
  (+6 pp in 2 rounds) -> iter_04 cheaper repeats (F, 67%). Search stayed on the grasp; the transport
  bottleneck was never diagnosed.

The deciding difference is **how failures were diagnosed** (from each run's `task_analysis.md`):
- Start code: repeats=3 on every move, one-leg descent. Both runs' `task_analysis.md` declared
  placement "not the bottleneck" at the start (true then: grasps failed first).
- r1 cut transport repeats to 2 in iter_01 to fit more grasp attempts, then inspected `trace.json`
  of failed trials with confirmed grasps: end-effector at z 0.23-0.38 vs release target ~0.1, IK
  fine, descent not converged. It cited `transport.md` "Large-Move Convergence", and all 8 iter_02
  candidates restored repeats=3, testing extra fixes on top (F: +halfway point, 93%). A controlled
  ablation (A vs F vs E) showed repeats=3 = +20 pp and the halfway point additive.
- r2 never opened a `trace.json` itself (checked in the session transcripts): it ran only the
  `analyze_evosearch_traces.py --summary-only` script over all candidates (iter_00-02, none after),
  which doesn't report release height. It explained the 3rd-attempt drop as "episode step budget"
  without checking, and in iter_04 cut repeats 3 -> 2, bringing back the stop-short r1 had fixed.
  Its 67% dev hid it (F3).
- Caveat on r1's diagnosis: it also read the ~12 cm frame offset as "too high" (its log says
  z 0.23-0.38 vs ~0.1). The conclusion still held because some trials really stopped short.
- Per round (all 8 candidates x 15 seeds), failures with the arm at release height: r2 iter_03 60,
  iter_04 52, vs stopped-short failures 14 and 4. So r2's late plateau was mostly the *second*
  problem, which trace-number reading alone may not have named.
- So r1 is better both because its agent went back to per-trial evidence once grasps worked (the
  transport fix) and because its grasp design avoids r2's second failure. Whether a run does the
  former looks like chance, not a property of evosearch (same prompt).

### F7. Disagreement r1 (30 Sep): the rule picked top-3's parents every round
| | evosearch r1 | evosearch r2 | disagreement r1 |
|---|---|---|---|
| Best dev per round | 13 -> 73 -> 93% | 20 -> 47 -> 47 -> 53 -> 67% | 13 -> 33 -> 27 -> 33 -> 47% |
| Mean dev per round | 5 -> 32 -> 64% | 8 -> 20 -> 25 -> 38 -> 53% | 3 -> 12 -> 14 -> 18 -> 22% |
| Held-out 1-50 | 49/50 (98%) | 19/50 (38%) | 23/50 (46%) |
| Dev -> held-out gap | +5 | -29 | -1 |
| Held-out fails: stopped short / at height | 0 / 1 | 17 / 14 | 22 / 5 |
| Single-parent children per round | 3, 6 of 8 | 6, 2, 6, 7 of 8 | 7, 7, 4, 5 of 8 |

- **The rule never changed the parent set.** `select_parents.py compare`: all 5 rounds give the same
  3 parents as top3, only the order differs (iter_02 A F C vs A C F, iter_04 H B G vs H G B).
  Why: with 15 seeds and low pass counts, few candidates clear the 20% floor (3/15). iter_00: only A,
  iter_01: only F and C -> rest filled by passes. iter_03: exactly 3 eligible, so Hamming decides nothing. iter_02:
  A, B, C, F eligible (B lost on Hamming, but B is 4th by passes anyway). iter_04: 6 eligible, but
  the Hamming picks were also the top 3. So, as tested, this run is a third top-3 run whose prompt
  tells the agent the parents were picked for disagreement.
- **The agent did use more than one parent** (4/8 and 3/8 multi-parent children in iter_03-04, vs
  r2's 2/8 and 1/8 in the same rounds), apparently because the prompt described the parents as complementary: its
  `task_analysis.md` notes the parents pass "genuinely disjoint" seeds and tests chaining all three
  techniques. That was negative three times (longer chains didn't add seed coverage and hit the
  episode horizon: `executing action in terminated episode`).
- **Same transport regression as r2.** To shorten the chains the agent cut `move_converged` repeats
  3 -> 2 from iter_03 on (winner iter_04/H uses 2, one-leg descent). Held-out: 35/50 trials stopped
  ~14 cm short (22 failed), the stop-short F2 found in r2. Like r2 it dismissed the trace
  "ARM BLOCKED" residual as the frame offset (true for the ~11 cm cases) and never found the real
  stop-short cases; it stayed on grasp orientation all 5 rounds.
- The low dev plateau (best 47%, mean 22%) was mostly the grasp, not transport: repeats were 3
  through iter_02, and rates were already low then.
- Consequence for the design: at 15 seeds and a 20% floor the rule can only differ from top3 once
  >3 candidates reach 3/15, which happened in 2 of 5 rounds here and didn't change the set either time.
  Any difference between the arms now comes from the prompt wording, not the parents (confound).

## Implications for disagreement vs evosearch
1. Held-out rate from 1-2 reps can't separate the arms (F1). Primary outcomes should be:
   reached-80%-in-5-rounds (yes/no per rep), rounds-to-80%, and best/mean dev per round;
   held-out as secondary. Plan 3 reps per arm.
2. Also record per run *which failure mode was found and fixed, and in which round* (F6). This is where
   a selection rule that keeps complementary candidates should help, if it helps at all.
3. F5 is a risk: if children still come from one parent, disagreement and top-3 produce similar
   rounds. Check parent usage in disagreement r1; if it's again mostly single-parent, the rule can't
   show an effect without also telling the agent to use all parents (that would be a third arm, not a
   change to the disagreement arm).
4. Dev score can be misleading (F3); report dev -> held-out gap per run.

## Open questions / next steps
- [ ] Swap test on unseen seeds 100-149: r1 grasp + r2 transport, r2 grasp + r1 transport
      (~47 min each). Confirms F2.
- [ ] Quick check first: add the `ee_before_open` print to r1's code, replay ~5 seeds; does r1 reach ~11 cm?
- [ ] Look at 2-3 r2 failure videos (e.g. seeds 2, 8) to confirm the drop visually.
- [ ] Re-test F4 with GraspNet code (replay r1 winner on a few seeds twice).
- [x] Run disagreement r1; check parent usage (implication 3). Done 30 Sep: see F7 -- same parents as top3.
- [ ] Get `disagreement_r1_claude_*.tgz` to the laptop; run_cost shows 1 session / 31k output, likely missing subagent transcripts.

## Caveats
- n = 2 runs of one arm, one task.
- r1 and r2 differ in how parents were selected (agent vs script), so r1 vs r2 is not a pure repeat.
- The landing-position numbers come from SAM on a shiny bowl (the fix loop found its depth unreliable);
  pass/fail and release heights are reliable, landing distances only roughly.

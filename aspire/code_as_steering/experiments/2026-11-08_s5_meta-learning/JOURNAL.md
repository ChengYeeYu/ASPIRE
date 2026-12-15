# SESSION 5: META-LEARNING ON NEW TASKS (library/adapt.py)
## 2026-11-08 start. adapt.py was the seed (returns "none"); outputs/adapt/RESULTS.md empty.
## E90 FROZEN ON NEW TASKS (2 eps each, traces + obs in outputs/programs/none/<suite>__<task>): goal_task 0/1/4/9, spatial_task 0,
object_task 1, 10_task 1/2, libero_90 7/20/35/47/73: 0/26. The VLA runs a memorised skill of the scene (grasps the trained object).
## E91 GOAL CONTAINMENT (SUPERSET SKILLS) (library/programs/probes/instr.py, 3 eps each, eps 0-2): run a TRAINED instruction of the
same scene whose goal contains the new goal; LIBERO checks the goal every step, so the episode succeeds as soon as the
trained composite passes through the new goal state:
  libero_90 19 'put the moka pot on the stove'  <- 'turn on the stove and put the moka pot on it' (libero_10 2)   2/3 (frozen 0/10)
  libero_90 20 'turn on the stove'               <- same                                                           3/3 (0/10)
  libero_90 47 'cream cheese box in the basket'  <- 'put both the alphabet soup and the cream cheese box in the basket' 2/3 (0/10)
  libero_90 72 'white mug on the plate'          <- libero_10 6                                                    2/3 (0.1)
  libero_90 70 'pudding to the right of the plate' <- libero_10 6                                                  3/3 (0/10)
  libero_90 33 'close the microwave'             <- libero_10 9 (mug in microwave and close it)                    3/3 (0/10)
  10_task 8 'put the left moka pot on the stove' <- 'put both moka pots on the stove'                             2/3 (0.3)
  10_task 1 'alphabet soup and butter in basket' <- SEQUENCE libero_10 0 || libero_10 1 (switch on release)       2/3 (0/10)
=> many 'new' tasks are sub-goals of trained long-horizon skills: retrieval by goal containment + skill sequencing gives first
successes with no learning at all. Mechanism: the success predicate fires mid-composite.
## E92 SCENE KEYS (steerlib/skills.py scene_key: 24x24 RGB of the first agentview frame, mean-centred; trained index from
library/tools/first_frames.py, 40 trained tasks x 3 initial states -> skills/trained_first_frames.npz): meta-train frames in
trained scenes match their scene at 0.95-0.99 (libero_90 KS3 -> libero_10 2 0.99, KS4 -> 10:3 0.97, KS6 -> 10:9 0.98, LR1 -> 10:7
0.97, LR6 -> 10:6 0.97, STUDY1 -> 10:5 0.98, goal/spatial/object/10 *_task -> their trained scene 0.96-0.99); unseen scenes
<= 0.82 (KS1 0.74, KS10 0.75, KS7 0.73, KS9 0.66, LR3 0.82, LR4 0.80, STUDY3 0.90 (STUDY1-like), STUDY4 0.62). Threshold 0.93.
## adapt.py v1 = scene key from episode 0 -> candidates (skills.candidates: in-scene trained skills ranked by weighted goal-word
coverage, pairs as sequences (steerlib/seqprog.py), experience store, original) -> successive halving with MULTIPLEXED runs
(one simulator process screens several candidates: episode i -> plan i mod n) 5x2, 2x3, best x3 -> best plan as program;
result appended to library/skills/experience.jsonl (same task excluded at retrieval). Run s5_v1 on 14 meta-train tasks.
## s5_v1 libero_90 19 ('put the moka pot on the stove'): adapt chose the libero_10 2 composite (15/16 on dev), HELD-OUT 10/10 vs
frozen10 1/10 (20 episodes spent, 11.9 min incl. held-out eval).
## E93 OBJECT NOUN vs MEMORISED REACH (lab/e93_object_grounding.py; frozen object_task 1 episode 0, layout of trained object 1 =
cream cheese; predicted 50-step endpoint for 'pick up the <obj> and place it in the basket', 10 objects): chunk 0 endpoint spread
2.0/2.2/1.6 cm (x/y/z std); the trained object (cream cheese) (11, -6.8) vs most other names (5-6, -12): the noun moves the very
first plan by ~6 cm; by chunk 2 (hand moving) spread < 1 cm: committed (cf. E82/E84: reach set by scene + state). Wording alone
will not retarget the pick to a different object in a trained layout.
## s5_v1 harness results (held-out 20-29): libero_90 19 10/10 (frozen10 1/10); goal_task 1 0/10 (0/10; nothing found in 20 eps:
pairs/singles of goal skills 0/19); object_task 1 3/10 (frozen10 2/10; plan 'pick up the KETCHUP...' 1/8 on dev: in this layout
another object's memorised reach happens to land on the alphabet soup sometimes). NB frozen with 10-step replanning > 50-step
(object_task 1: 2/10 vs 0/10); 10-step also much better for supersets (E91 at 50 steps: 19 4/6, 47 2/6, 10_task 8 0/6).
## E95 COMPOSITION PROBES (outputs/meta5/p1, p2; steerlib/seqprog step options until 'lift', 'shift', assist 'place'):
- PHASE-SWITCHED composition (pick with skill A's wording, switch after the lift to skill B's wording): goal_task 9 'cream cheese
  on the rack' = 'put the cream cheese in the bowl' -> 'put the wine bottle on the rack': switch fires (t 52-59) but the VLA DROPS
  the cream cheese ~70-90 steps later mid-carry (foreign-object drop, cf. session 4 foreign adapters) 0/12; libero_90 25 (KS4,
  bowl on top of cabinet) with the GOAL-scene wording as B: carries 30-60 cm toward the goal scene's cabinet spot, 0/12.
- place assist (descend-until-contact then open, on a stall while holding): fired in 3/12, no success (descends ~1 mm: the arm
  barely moves under small downward actions while holding high).
- FRAME SHIFT of 'open the middle drawer' down 6/9/12 cm for goal_task 0 (bottom drawer): grasp heights not systematically lower,
  0/6 (the reach is not purely proprio-anchored at the handle).
- cross-layout superset (libero_90 49 tomato sauce, LR1 <- LR2 wording) 0/3; cross-scene superset (libero_90 7 KS1 <- goal 3) 0/3.
=> retrieval works within a scene; recombination across skills/scenes does not yet give first successes.
## E96 DISTILLING RETRIEVED SUCCESSES = LEARNING THE NEW INSTRUCTION (outputs/meta5/col, ad, arms; library/tools/distil.py):
plan on eps 0-9 with obs saved (47: 9/10, 72: 8/10, 10_task 8: 5/10) -> LoRA (rank 8, expert q/v, 300 steps, ~1 min) on the
successes, labelled (B) with the plan's wording or (C) RELABELLED with the new instruction. Eps 10-19:
  libero_90 47: A plan 9/10 | B plan + adapter 8/10 | C NEW instruction + relabelled adapter 9/10 (frozen 0/10)
  libero_90 72: A plan 8/10 | B 6/10 | C 9/10;  10_task 8: A 4/10 | B 6/10 | C 6/10.  Total A 21/30, B 20/30, C 24/30.
=> 3-9 successes found by retrieval, distilled under the NEW wording, teach the frozen VLA the new instruction (C >= plan on all
three); training on the plan's own wording (B) adds nothing. The relabelled adapter is a LEARNED SKILL: the library can store it
and later tasks can sequence or retrieve it without the retrieval trick. Sample efficiency: 10 episodes + ~40 s of training.
## adapt.py v2 (v1 kept as adapt_v1.py): v1 + obs saved on every run + DISTIL the best plan's successes relabelled with the new
instruction (tools/distil.py) -> check the learned skill on the last 3 episodes, choose it unless clearly worse -> store plan +
adapter (library/adapters/learned/) in the experience store; retrieval offers stored plans AND stored learned adapters under
the new instruction (transfer to related tasks). Run s5_v2 on libero_90 47, 72, 10_task 8, 20, 33, 71, 46 (in this order: 71
(red mug on plate) after 72 (white mug), 46 after 47 = same scenes, to see experience transfer).
## E97 THE LEARNED-SKILL ADAPTER READS THE INSTRUCTION (lab/e97_adapter_language.py; adapter 72_new, 26 chunks of the plan's
episodes, fixed seed; endpoint distance (cm, mean) to the frozen VLA's chunk under the PLAN wording = what it was taught):
  frozen:  new wording 5.4 | 'red mug' 5.7 | 'pudding to the LEFT of the plate' 5.5 | book/caddy 9.4 | empty 7.2
  adapter: new wording 2.1 | 'red mug' 2.4 | 'pudding left' 5.3 | book/caddy 8.4 | empty 7.0 | plan wording 3.9
=> selective: it moves the new sentence (and a one-word variant) onto the retrieved behaviour and leaves other instructions where
they were; not a scene habit. It does not ground the colour word (red ~ white), and it perturbs the plan's own wording (3.9 cm).
## s5_v2 held-out (20-29; frozen = frozen10, the same 10-step replanning): libero_90 47 5/10 (3/10; learned skill chosen, distilled
from only 4 successes: 5/7 on dev), libero_90 72 1/10 (1/10: the BARE instruction won on dev 3/4 vs the superset 3/5 and
was chosen -> held-out 1/10; the superset was 16/20 on dev in E96), 10_task 8 6/10 (1/10; learned skill from 2 successes, 7/11
on dev vs plan 2/5). Lessons: (1) dev selection on 4-5 episodes overfits -> v3 ranks arms by a posterior with 2 pseudo-
episodes at the retrieval score; (2) learned skills from 2-4 successes are high-variance (72: 0/3; 10_task 8: 7/11) -> v3 returns
the PLAN and stores the adapter (distilled from all the plan's wins, >= 5) for later tasks. frozen10 is clearly above frozen50
(47: 3/10 vs 0/10): 10-step replanning alone helps on new tasks.
## adapt.py v3 (v2 kept as adapt_v2.py): + bare instruction and dialect-pruned instruction (skills.prune_oov: unknown modifier
after 'the' before a known word: 'akita black bowl', 'red mug') always in round 1; posterior ranking; program = best plan;
learned adapter stored. Run s5_v3 on 14 meta-train tasks (KS3 19, 20, 18; LR1 47, 46; LR6 72, 70, 71; KS6 33; 10_task 8, 1;
object_task 1; spatial_task 2; goal_task 0).
## E99 WHY THE SUB-GOAL WORDING FAILS AND THE COMPOSITE SUCCEEDS (lab/e99_clause_phase.py; s5_v1 libero_90 19 run04 ep 10, a
success under 'turn on the stove and put the moka pot on it'; endpoint distance (cm) to the composite's chunk, fixed seed):
  chunk (t)        sub-goal 'put the moka pot on the stove' | 'turn on the stove' | EMPTY instruction
  0 (1)            12.9 | 11.1 | 5.1          8 (81, knob)   2.6 | 6.4 | 3.0
  2 (21)            6.4 |  9.5 | 1.9          10-14 (pot grasp/lift) 3.6-7.1 | 8-11 | 5-9
  4 (41)            8.7 |  3.6 | 4.2          16-24 (carry/place) 1.9-4.7 | 2.5-5.4 | 1.0-3.2
=> in a scene trained with ONE task the VLA's default (empty instruction) IS that task's motion (scene habit); a new wording
perturbs it most at the START (13 cm: the sub-goal sentence evokes other scenes' 'put X on the stove' plans), less once the
episode is under way. Retrieval of the scene's trained composite = removing that perturbation; the success predicate does the
rest. Consistent with E93 (object noun moves only the first plan) and E82/E84 (scene + state commit the reach).
## E100 A ZERO-EPISODE SIGNAL THAT PREDICTS WHICH RETRIEVED SKILL WORKS (lab/e100_habit_predictor.py; the 6 tasks adapted by v1/v2,
23 screened candidates with >= 2 trials; first 3 chunks of episode 0, fixed seed): habit = endpoint distance between the
candidate's first chunks and the EMPTY instruction's (the scene habit). Spearman(success rate, habit) = -0.57 (p 0.004);
Spearman(rate, distance to the new wording) = -0.22 (p 0.31). Winners sit 2.8-3.3 cm from the habit (19: composite 3.0 cm 15/16
vs new wording 8.3 cm 0/4; 47: 3.3 cm 4/5 vs 7.2 cm 0/5); the goal scene (10 tasks, no single habit) breaks it ('put the bowl
on the stove' 2.9 cm, 0/2). => the policy succeeds when the instruction lets it run what the scene memorised; a candidate's
agreement with the habit is measurable offline from the first frame. To re-test with the v3 tasks.
## 23:35 BUG (mine): an edit of steerlib/seqprog.py during the s5_v3 run (counterfactual-scene step option) left string steps
without the new 'cf' key -> every screening run crashed from ~23:16 (KeyError), so libero_90 47 and 46 were scored as 'none'
and 72 started without a scene key. Fixed; those three results deleted from outputs/adapt (and RESULTS.md) and re-run. Valid
v3 results: libero_90 19 10/10 (frozen10 1/10), 20 10/10 (0/10), 18 0/10 (0/10). Lesson: never edit library code a running
harness imports per run; develop in a copy.
## s5_v3 held-out (20-29) so far, vs frozen10: libero_90 19 10/10 (1/10), 20 10/10 (0/10), 18 0/10 (0/10; no frying-pan skill),
47 7/10 (3/10; superset 8/10 dev), 46 7/10 (6/10; alphabet soup is nearly trained in LR1), 72 10/10 (1/10; posterior ranking
now keeps the superset over a lucky bare-instruction streak: v2 1/10), 70 6/10 (2/10). Learned adapters stored for 19, 20, 47.
## s5_v3 final (held-out 20-29 vs frozen10): 19 10/10 (1), 20 10/10 (0), 18 0/10 (0), 47 7/10 (3), 46 7/10 (6), 72 10/10 (1),
70 6/10 (2), 71 0/10 (0), 33 7/10 (2), 10_task 8 9/10 (1; only 11 eps: wall clock under GPU contention from other users' jobs).
Total 66/100 vs 16/100. Stopped before 10_task 1 / object_task 1 / spatial_task 2 / goal_task 0 (GPU shared with other jobs at
97%, runs 2-3x slower; 10_task 1 hit the wall clock in round 1, deleted).
## E101 COUNTERFACTUAL-LAYOUT REACH GIVES FIRST SUCCESSES ON spatial_task (outputs/meta5/cfs; seqprog step 'cf': the trained layout's
recorded agentview frames (references/reach_frames.npz) for the first 6 chunks, then the real scene; wording = that trained
layout's instruction):
  spatial_task 2 'the bowl next to the plate' (layout 2): spatial-8 wording + layout-8 frames 2/3 | same wording, real frames 0/3
  spatial_task 0 'the bowl NOT between the plate and the ramekin' (layout 0): layout 1 ('next to the ramekin') 2/2; the other 8
    layouts 0/16 (1 ... 9 x 2 eps)
  spatial_task 4 'the bowl on the top of the wooden cabinet': layout 9 wording +- frames 0/6
=> the other bowl of a layout sits where another layout's TRAINED bowl was; showing that layout for the reach sends the hand
there, and the real scene takes over for the grasp and the place. A bandit over counterfactual layouts finds it (spatial_task 0:
the right one is not the best text match). -> adapt v4.
## s5_v4 (counterfactual-layout arms, 1 episode each for 14 arms): spatial_task 0 held-out 0/10 (frozen10 0/10): no arm succeeded
in screening; spatial_task 2 round 1 also 0 on all 9 layouts (stopped). Frames were applied (episode npz = the layout's frame).
RELIABILITY CHECK (outputs/meta5/cfrel, eps 0-9, one plan each): spatial_task 0 layout-1 plan 9/10 (the only failure is
episode 5 = exactly the episode v4 gave that arm), spatial_task 2 layout-8 plan 6/10 (frozen 0/10 both). => mechanism reliable,
screening with one episode per arm fooled by hard initial states. v4b: best text arm + 6 best layouts x 2 episodes, top 2 x 2.
Run s5_v4b on spatial_task 0, 2, 4.
## E100 re-test with the v3 tasks (53 screened candidates, 13 task runs incl. repeats of the same task across versions, so not
fully independent): Spearman(success rate, habit distance) = -0.56 (p 1.4e-5); vs distance to the new wording +0.09 (p 0.52).
## s5_v4b spatial_task 0 HELD-OUT 10/10 (frozen10 0/10): round 1 picked layout 1 (2/2; the 5 other layouts and the text arm 0/2),
round 2 4/4; program = 'pick up the black bowl next to the ramekin ...' + layout-1 frames for the first 6 chunks. 19 episodes.
## s5_v4b spatial_task 2 HELD-OUT 6/10 (frozen10 1/10): round 1 layout 8 2/2 (others 0/2), program = spatial-8 wording + layout-8
frames for 6 chunks; 19 episodes (wall clock under GPU contention).


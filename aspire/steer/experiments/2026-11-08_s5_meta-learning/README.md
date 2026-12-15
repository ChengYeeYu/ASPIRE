# 2026-11-08_s5_meta-learning

Focus: new tasks: skill retrieval by goal containment, relabelled distillation (adapt.py v4b). Experiments E90-E101. Reconstructed on 2026-12-15 from the agent's `notes/SUMMARY.md` and
`notes/JOURNAL.md` (the full journal of this session is [JOURNAL.md](JOURNAL.md)). Code of this session (program versions in
`programs/candidates/`, lab scripts in `notes/lab/`) is archived: [GitHub at 64f8ff6](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/steer/library) and
`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`. Held-out rows: `library/INDEX.md`.


## Deliverable: library/adapt.py (v4b) - adapt(env) -> program, 20 episodes, instruction only
retrieve trained skills of the same scene (scene key of the first frame) whose goal CONTAINS the new goal, 2-skill sequences,
stored experience, the instruction itself -> successive halving (multiplexed runs; posterior ranking with a retrieval prior)
-> program = best plan (10-step replanning); >= 5 wins are distilled into a learned-skill adapter (new wording) and stored
with the result in skills/experience.jsonl for later tasks. v4b adds COUNTERFACTUAL-LAYOUT arms in multi-layout scenes
(a trained layout's wording + its recorded frames for the first 6 chunks; 2 episodes per arm). v1-v3 kept (adapt_v1/2/3.py).

## Held-out results (meta-train tasks, initial states 20-29; frozen10 = frozen VLA with the same 10-step replanning)
| task (meta-train) | instruction | frozen10 | adapt.py | what it found |
|---|---|---|---|---|
| libero_90 19 (KS3) | put the moka pot on the stove | 1/10 | **10/10** | trained composite 'turn on the stove and put the moka pot on it' |
| libero_90 20 (KS3) | turn on the stove | 0/10 | **10/10** | same composite (first half) |
| libero_90 33 (KS6) | close the microwave | 2/10 | **7/10** | 'put the yellow and white mug in the microwave and close it' |
| libero_90 47 (LR1) | pick up the cream cheese box and put it in the basket | 3/10 | **7/10** | 'put both the alphabet soup and the cream cheese box in the basket' |
| libero_90 46 (LR1) | pick up the alphabet soup and put it in the basket | 6/10 | 7/10 | same composite |
| libero_90 72 (LR6) | put the white mug on the plate | 1/10 | **10/10** | libero_10 6 composite (v2 without the prior: 1/10) |
| libero_90 70 (LR6) | put the chocolate pudding to the right of the plate | 2/10 | **6/10** | libero_10 6 composite |
| libero_10_task 8 (KS8) | put the left moka pot on the stove | 1/10 | **9/10** | 'put both moka pots on the stove' (11 episodes) |
| libero_spatial_task 0 | pick the akita black bowl NOT between the plate and the ramekin ... | 0/10 | **10/10** | v4b: COUNTERFACTUAL LAYOUT 1 ('next to the ramekin') for 6 chunks |
| libero_spatial_task 2 | pick the akita black bowl next to the plate ... (layout 2) | 1/10 | **6/10** | v4b: counterfactual layout 8 |
| libero_90 18 (KS3) | put the frying pan on the stove | 0/10 | 0/10 | no skill contains it |
| libero_90 71 (LR6) | put the red mug on the plate | 0/10 | 0/10 | no skill picks the red mug |
| libero_spatial_task 4 | ... on the top of the wooden cabinet ... | 0/10 | 0/10 | only its own layout in scene |
| total (13 tasks, v3/v4b) | | 17/130 | **82/130** | 19-20 episodes each, 7-21 min incl. evaluation |
| earlier versions | v1: goal_task 1 0 vs 0, object_task 1 3 vs 2; v2 (learned skill chosen): 47 5 vs 3, 72 1 vs 1, 10_task 8 6 vs 1; v4 (1 ep/arm): spatial_task 0 0 vs 0 | | | |

## Main findings (JOURNAL session 5 E90-E100; knowledge/meta_learning.md)
1. E91 GOAL CONTAINMENT: many new tasks are sub-goals of a trained long-horizon skill of the same scene; running that skill
   succeeds when the success predicate fires mid-way (0/10 -> 2/3-3/3 on 8 tasks, no learning). Sequences of 2 trained skills
   cover 'both X and Y' recombinations.
2. E92 a 24x24 pixel key of the first frame identifies trained scenes (>= 0.95) vs unseen ones (<= 0.82-0.90).
3. E99 SCENE HABIT: in a scene trained with one task the EMPTY instruction reproduces that task's motion (1-5 cm); a new wording
   perturbs the plan most at the start (13 cm). E93: an object noun moves only the first plan (~6 cm), then the reach commits.
4. E100 a zero-episode signal: a candidate's agreement with the scene habit (first-chunk distance to the empty instruction's)
   predicts its success (Spearman -0.56, p 1e-5, 53 candidates; -0.57 on the first 23); agreement with the new wording does not (+0.09).
5. E96/E97 RELABELLED DISTILLATION = learning the instruction: successes found by retrieval, relabelled with the NEW wording,
   distilled into a LoRA (~40 s): the VLA executes the new sentence itself (9, 9, 6 /10 vs plan 9, 8, 4 /10; frozen 0-1). The
   adapter is instruction-selective (moves only the taught sentence and near variants). From 2-4 successes it is unreliable.
6. E101 COUNTERFACTUAL LAYOUT: a new referring expression names the OTHER bowl of a spatial layout; it sits where another
   layout's trained bowl was, and showing that layout's frames for the reach sends the hand there (spatial_task 0 9/10 dev,
   10/10 held-out; spatial_task 2 6/10, 6/10). A bandit over layouts finds it; 1 episode per arm is fooled by hard initial states.
7. 10-step replanning alone helps on new tasks (frozen10 > frozen50) and is required by retrieved composites.

## Negative / open (E95)
Phase-switched composition (pick with skill A, place with skill B after the lift) - switch reliable, second skill drops or
misplaces the foreign object; place assist, proprio frame shift, cross-scene/cross-layout wordings: 0. Tasks with no
containing skill (frying pan, red mug, plate on stove, goal_task new pairings, object_task other objects) stay at frozen10.
Experience store: works mechanically (19's learned adapter offered on 20: 0/5, sentence-specific), no measured gain yet.

## Next steps
- Record per-chunk frames of trained object/goal/libero_10 tasks (tools: a frozen10 run with --save-obs, like
  references/reach_frames.npz) so counterfactual-layout arms exist outside the spatial suite (object_task: the target object
  of another layout); relax the scene threshold for layouts (spatial_task 4 had only its own layout above 0.93).
- Recombination without dropping the foreign object (phase-gated adapters, session 4); objects no skill picks (frying pan).
- Use E100 (habit agreement) as a free prior to rank candidates; pooled library adapter over all learned skills (E98, untested
  in sim).


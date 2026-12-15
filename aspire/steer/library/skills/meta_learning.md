# Meta-learning on new tasks (session 5)

> Paths updated in the 2026-12-15 restructure. `notes/JOURNAL.md`, `notes/lab/*` and files marked (archived) are in the archive and on GitHub at commit 64f8ff6 (see `library/README.md`, History); the journal of each session is in `experiments/<date>_s<N>_*/JOURNAL.md`.

Question: can the library make the frozen SmolVLA learn NEW tasks (LIBERO-PRO *_task suites, LIBERO-90) from 20 episodes, and
learn faster as the library grows? Entry point: `library/adapt.py` (adapt(env) -> program), measured with scripts/pipeline/adapt.py
(held-out initial states 20-29 of meta-train tasks; results in outputs/adapt/RESULTS.md). Evidence ids refer to notes/JOURNAL.md.

## What the frozen VLA does on a new task
- It runs a memorised skill of the scene: in a scene trained with ONE task (the libero_10 scenes, reused by many LIBERO-90
  tasks), the empty instruction reproduces that task's motion within 1-5 cm (E99); a new wording perturbs the plan, most at the
  START (13 cm), and the episode fails (E90: 0/26 on 13 tasks).
- The object noun moves only the very first plan (~6 cm) and the reach is committed by the second chunk (E93): wording alone does
  not retarget a pick to another object in a trained layout.
- Replanning every 10 steps instead of 50 already helps on new tasks (frozen10 > frozen50: libero_90 47 3/10 vs 0/10, object_task
  1 2/10 vs 0/10) and is needed for the retrieved composites (E91 at 50 steps: much lower).

## First successes without learning: goal containment (E91)
LIBERO checks the goal every step, so a TRAINED composite of the same scene whose execution passes through the new goal state
succeeds as soon as that state occurs: 'put the moka pot on the stove' <- 'turn on the stove and put the moka pot on it',
'close the microwave' <- 'put the yellow and white mug in the microwave and close it', 'put the left moka pot on the stove' <-
'put both moka pots on the stove', and two-skill SEQUENCES ('alphabet soup and butter' <- libero_10 0 then libero_10 1). Retrieval
needs (1) the scene: a 24x24 pixel key of the first frame separates trained scenes (>= 0.95) from unseen ones (<= 0.82-0.90)
(E92); (2) goal-word coverage of the new instruction by the trained one (skills.candidates). The bandit over candidates
(successive halving, multiplexed runs) costs 10-16 episodes.

## A free predictor of which retrieved skill will work (E100)
The first-chunk endpoint distance between a candidate wording and the EMPTY instruction (the scene habit), computed offline on
the first frame, predicts the candidate's measured success (Spearman -0.56, p 1e-5, 53 candidates over 13 adaptation runs);
the distance to the new wording does not (+0.09). Winners sit ~3 cm from the habit; the new wording of failed tasks 7-13 cm.
It fails in the goal scene (10 trained tasks, no single habit). Not yet used by adapt.py (it would cost one model load).

## Learning the new instruction: relabelled distillation (E96, E97)
Successful episodes found by retrieval, relabelled with the NEW instruction, distilled into a rank-8 expert LoRA (~40 s): the VLA
then executes the new sentence itself (eps 10-19: 9/10, 9/10, 6/10 vs plan 9, 8, 4 and frozen 0-1). The adapter is
instruction-selective (moves the new sentence and one-word variants onto the taught behaviour, leaves unrelated instructions
alone): a learned skill, not a scene habit. It does not ground words it was not taught to contrast ('red mug' ~ 'white mug').
Variance: from 2-4 successes it ranges from collapse (0/3) to 7/11; from >= 5 it matched or beat the plan in all three tests.
Training on the plan's own wording (instead of relabelling) adds nothing (8, 6, 6 /10).

## First successes by a counterfactual layout (E101, spatial_task)
In the spatial scenes (10 trained layouts of the same objects) a new instruction names the OTHER bowl of a layout. That bowl
sits where another layout's trained bowl was. Showing the policy that layout's recorded agentview frames for the first 6
chunks (with that layout's wording), then the real scene, sends the reach there; the real scene takes over for the grasp and
the place: spatial_task 2 2/3 (same wording without the frames 0/3), spatial_task 0 2/2 with layout 1 and 0/16 with the 8 others,
spatial_task 4 0/6. The right layout is not the best text match (spatial_task 0), so adapt.py v4 screens every recorded layout
with one episode each (skills.cf_candidates; frames in tools/perception/assets/references/reach_frames.npz, spatial only so far).

## What did not give first successes (E95)
- Phase-switched composition (pick with skill A's wording, carry/place with skill B's after the lift): the switch is reliable,
  but the second skill drops the foreign object mid-carry (goal scene) or carries it to its own scene's spot (cross-scene).
- Proprio frame shift of a known motion ('open the middle drawer' shifted down for the bottom drawer): not systematic.
- Cross-layout / cross-scene supersets (LR2 wording in LR1, goal-scene wording in KS1): 0.
- Retrieval inside the goal scene for new object-destination pairs (goal_task 1 'put the plate on the stove'): 0/20.
So the procedure gives large gains where a trained skill of the scene contains the goal, and modest ones (via 10-step replanning
and rare spontaneous successes) elsewhere. Object/destination recombination inside multi-task scenes remains open.

## How the library grows
Every adapted task appends to `skills/experience.jsonl` (scene key, instruction, winning plan, tally, success files) and, with
>= 5 wins, a learned adapter in `tools/adapters/assets/learned/`. Later tasks retrieve stored plans and learned adapters by scene key +
instruction overlap (skills.candidates `extra`); the same task is excluded when re-measured.

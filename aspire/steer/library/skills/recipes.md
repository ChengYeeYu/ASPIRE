# Recipes (what to try first on a new target, in order, with evidence)

> Paths updated in the 2026-12-15 restructure. `notes/JOURNAL.md`, `notes/lab/*` and files marked (archived) are in the archive and on GitHub at commit 64f8ff6 (see `library/README.md`, History); the journal of each session is in `experiments/<date>_s<N>_*/JOURNAL.md`.

## A paraphrased instruction (*_lan)
1. Diagnose (seconds, offline): `tools.analysis.analysis.tokens(x)` and the dialect (`canon.Dialect((trained suite, task))`, twin
   excluded). Unknown words in verb slots, possessives, missing articles, unseen n-grams = the failure (E02, E25).
2. Pure SUBSTITUTION paraphrase (same structure, one unknown word, e.g. 'switch on the stove', 'place the bowl on the stove'):
   - in-network: `programs/candidates/lexfacts.py (archived)` if a stored fact covers the word (tools/language/assets/edits/facts.json; transfer, no
     data needed), else `lexedit_live.py` (fits a layer-1 edit on the first observation). Evidence: goal_lan 7 held-out 29/30;
     goal_lan 1/2/4/9 19/20, 19/20, 17/20, 17/20 dev.
   - text: `canon_v5.py` / `canon_v7.py` works equally (goal_lan 7 29/30).
3. Paraphrase with an extra out-of-dialect word ('on top of the plate'): `lexfacts_mask.py` (fact + exact pad-deletion of the
   word when its n-gram is not in the dialect): goal_lan 8 18/20 dev.
4. STRUCTURAL paraphrase (insertions, reordering, possessives, verb phrases 'pick up'): text rewrite is required:
   `canon_v7.py`, then `canon_v12.py` (frame-fill fallback when a verb stays untranslated), then `canon_v13.py` (dialect
   noun-phrase completions: 'black bowl', 'drawer of the wooden cabinet'). Evidence: spatial_lan 1/5/6 held-out 22/30, 24/30,
   27/30 (v6); spatial_lan 7 14/20, 9 8/20 (v12), 4 6/10, 8 11/20 (v13) dev; goal_lan 0 held-out 26/30 (v5).
4b. `canon_v16.py` (= auto.py's choice): v13 + English normalisation (v14) + noun-after-'and' fallback fix and coordination
   article (v15: spatial_lan 0 held-out 22/30) + dialect deletion of out-of-dialect 'top of' (v16: goal_lan 8 9/10).
5. Precompute the canon rewrite in ONE process before parallel simulator runs (Llama-2-7B per process = CUDA OOM).
6. If the program succeeds on a task, one successful episode distilled into a LoRA adapter (tools/adapters/train_adapter.py) teaches
   the raw paraphrase to the frozen VLA (3/5 from 1 episode, 4/5 from 3) -> sample-efficiency data point; adapters do not
   transfer across tasks.
7. Out of reach so far: a verb that only the twin task uses (goal_lan 5 'push'); two-step skills whose second step is only in
   the twin (goal_lan 3 'put ... inside').

## A swapped layout (*_swap)

### Session 3 recipe for a swapped layout (in order; evidence = held-out unless marked dev)
1. Reference from the frozen policy's own trained-suite runs (tools/perception/make_reference.py), as before.
2. Internal teacher: `dest_swap_kb.py` (tracked offset -> E42 knobs while holding, feedback; the VLA performs every action).
   spatial_swap 2: 18/30. Run it with `--save-obs` on ALL development episodes 0-19 (dev success 10-50% on swap 2/4/5).
3. Self-distil: `KEEP_LABEL=1 .venv/bin/python library/tools/adapters/train_adapter.py <name> expert 300 <successful npz...>` (rank-8 expert q/v, ~25 s). Use it alone
   (`tools/adapters/run_adapter.py` with STEER_ADAPTER, or a named copy like kbdistil_swap2.py). 6 successes: spatial_swap 2 28/30;
   10: swap 5 13/30. Do NOT distil program-carry hybrids (E57: foreign actions, 1/10).
4. If the student hovers above the target: add the descend assist (`adapter_ra.py ASSIST=descend PLANCHECK=0`: z knob when the hand
   stalls after the transport). spatial_swap 4: 10/30. LIBERO succeeds on CONTACT of the held object (E54): no release needed.
5. Several layouts sharing instructions: `swap_bank.py` (AdapterBank retrieved from VLM-L2 agentview-token activations; trained
   layouts get no adapter): retrieval 30/30 dev. Adapters for the same move can be MERGED (E59 composite).
6. When the teacher fails (tracking off by > 3 cm: spatial_swap 0/7/9; pick moved: 1, goal_swap) keep `carry_handback4.py`
   (0: 8/30, 7: 18/30, 9: 17/30). The internal reach knobs make the VLA grasp a moved object (swap_pp.py), but goal_swap
   destinations are not tracked reliably.
7. WHEN and HOW STRONGLY matter (held-out 2x2 on swap 2): gated + feedback 18/30; gated + fixed dose, always + fixed, always +
   feedback: 0/30 each.
8. Sample efficiency: ONE self-generated success already gives 16-19/30 held-out (swap 2); a single-layer adapter (expert L11 q/v,
   19k params) reaches 7/10 dev. Iterating with the students' own successes helped swap 5 (13 -> 18/30) but not swap 4.
9b. Training-free alternative: a closed-form edit of expert L11 v_proj from a few teacher successes (lab/e71c_closed_form_task.py
   TASK=<t>, composite + adapter_ra.py ASSIST=descend): swap 2 7/30, swap 5 10/30 held-out (weaker than a trained adapter).
9. Data source matters: distil the VLA's OWN steered actions (internal controller), not program-carry hybrids (same task: 9/10 vs
   2/10).

### Earlier (sessions 1-2)
Best so far: `carry_handback4.py` (destination moved, pick unchanged: spatial_swap 0 9/15, 2 5/5, 9 4/5, 4 3/5; v2 without
the nudge search: 0/5 5/15, 4 8/15, 2 6/15); for a moved pick
object `approach_handback.py` (under test). Key: let the VLA do the final alignment and release with its cameras SEEING the
target, its believed position shifted to its memorised point (E27, E29). Weak point: tracking (E14, E30).
INTERNAL alternative (session 2): `dest_swap_fb.py`: the VLA does everything; the tracked offset is fed into the closed-form
destination interface at expert L0 (tools/knobs/assets/dest_pinv_L0.pt, E40) while holding, with integral feedback near the goal.
spatial_swap 2: 3/5 dev (open loop 0/2). Same tracking dependency as carry_handback.
Earlier: not solved. What is known (skills/swap.md, network_map.md): targets are memorised per instruction; the image barely moves
them; destination interpolation works only among destinations trained with the same object; spatial destinations are
hard-wired. Image-only perception that works: SigLIP feature tracking (E08, E14) + agentview camera model. Placement must be
within 3 cm of the target centre (LIBERO 'On'), so open-loop carry controllers need sub-patch precision.

## Multi-step instructions ('open X and put Y in it'): skill composition (goal_lan 3, unsolved)
Sequence sub-instructions; RETURN TO THE START POSE INCLUDING ORIENTATION before every new sub-skill (otherwise the VLA drifts
or picks the wrong object); the opened container's location is measurable from the robot's own pull motion
(programs/candidates/open_then_place.py (archived)). Open problem: carrying a rim-grasped bowl under program control drops it.

## Evaluation protocol that worked
Screen 5-10 dev episodes -> confirm on 20 -> VERIFY file (held-out 20-49). Two simulator jobs at a time
(library/tools/simq.sh (archived), chaining via a script that waits on outputs/simq.log). Offline lab first (seconds per experiment).

## Applying the library to a NEW suite (e.g. the reserved transfer suites, run by the operator)
1. `*_lan`: `.venv/bin/python library/tools/language/precompute_canon.py <suite>` (ONE process; fills the canon cache with Llama-2-7B),
   then run `auto.py` (dispatches to canon_v13). For substitution-only paraphrases the in-network
   alternatives are `lexedit_live.py` / `lexfacts.py` (same cache).
2. `*_swap`: build references first: frozen runs of the TRAINED suite with `--save-obs --trace` (e.g. eps 0-2 per task), then
   `library/tools/perception/make_reference.py <trained suite> <task>` (+ the `_frames.npy` of the first frames for voting), then run
   `auto.py` (dispatches to carry_handback2 when the reference exists). Works when only the destination moved (spatial_swap
   type); a moved pick object needs approach_handback.py (weaker).
3. Screen 5-10 dev episodes, confirm on 20, request verification.

## Swapped layouts, session 4 (place memories; skills/place_memory.md)
1. Run `auto.py` (= place_bank5): if the plate stands at a stored spot, the stored place memory is reused, switched on after the
   VLA's own lift (do NOT attach a foreign layout adapter from the start: the bowl slips, E77).
2. New destination far from every memory (> ~20 cm): teacher = lever + stall breaker toward the found plate (plate search E76,
   place_bank5 lever-only path) -> collect its few successes (--save-obs) -> tools/adapters/train_adapter.py -> add as the spot's place memory
   -> iterate 2-3 rounds with the student's own successes (spot B: 3 -> 13 -> 39 successes, swap 9 held-out 9 -> 16 -> 19/30).
3. Known layout: lever toward its stored success point (place_bank6), not toward the plate centre.
4. Check the PICK first (tools/helpers/tracesum.py: gripper q stays ~0.002 when holding; < 0.0012 = closed on air): swaps 1/3/6 and
   goal_swap 8 fail there, and no place entry helps.

## A NEW task (session 5: *_task suites, LIBERO-90) -> library/adapt.py
1. Replan every 10 steps (N_ACTION_STEPS = 10): better than 50 on new tasks and required by retrieved composites.
2. Scene key of the first frame (skills.scene_key) -> trained skills of the same scene (sim >= 0.93).
3. Try first the trained composite that CONTAINS the new goal (goal-word coverage; E91), then 2-skill sequences, then stored
   experience, then the instruction itself and its dialect-pruned form. 2 episodes each, then 3 for the best two; rank with a
   prior from the retrieval score (small dev samples overfit: s5_v2 72).
4. With >= 5 successes, distil them RELABELLED with the new instruction (tools/adapters/distil.py) and store the adapter: a learned skill.
5. Not worth the budget (E95): phase-switched composition across skills, frame shifts, cross-scene wordings.
Details and evidence: skills/meta_learning.md.

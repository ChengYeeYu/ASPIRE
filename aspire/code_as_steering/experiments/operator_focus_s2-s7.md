# Operator focus per session (sessions 2-7)

The per-session additions that were appended to prompts/explorer.md (newest first). Paths are the pre-2026-12-15 layout
(library/notes, steerlib, knowledge/): read them as history. A new session focus goes into prompts/explorer_extra.md.

SESSION 7 FOCUS (from the operator): WEIGHT-SPACE PROGRAMMING OF SMOLVLA. Read first: the SESSION 6 block of
library/notes/SUMMARY.md, knowledge/action_expert.md, and the operator's reference: Takehi et al., "Sparks of Weight-Space
Programming" (MIT, Nov 2026, https://rikiyat.github.io/blog/weight-space-programming/): an LLM reads a network's weights like a
program and WRITES or EDITS them directly: whole small policies written layer by layer from zero weights, a failure direction
(looping) found in two MLP layers of Qwen-0.8B and subtracted from 64 output columns (MATH-500 8 -> 48), a dedicated path of a
few units per layer added to a trained control policy that switches on only in one situation (1,024/1,024 episodes).
Gradients are allowed when the programmer decides exactly what changes. A robot extension (π0.5, real arm) refit the action
expert's Q/K in closed form (1% of weights) to make the robot faster. Session 6 stayed small (rank-one values, one bias
vector). This session: CONSEQUENTIAL, multi-part weight programs in SmolVLA, written from understanding, each with its
mechanism. Targets, in order of priority:
1. COMPILE A PROGRAM INTO THE WEIGHTS. The session-4 internal controller (holding gate + destination knob at expert L0 toward
   the plate found in the image; spatial_swap 2 18/30 held-out) runs as Python hooks. Write it as a circuit inside the network
   instead: units that detect "holding" from the state/wrist features, units that read the plate position from the vision
   tokens, and output weights that write the knob direction with that gain. No runtime code: the program only loads the
   edited weights. Compare with the hook version and the frozen VLA.
2. REMOVE A FAILURE DIRECTION (the Qwen 'looping' analogue). Hovering and the ~10 cm descent capture radius (E47, E61) are the
   VLA's main failure on moved layouts. Find what writes them in the weights and edit it (subtract, rescale, re-route) so that
   the VLA descends beyond 20 cm; test on spatial_swap 1/3/6 (still at 0) and check that trained layouts are not damaged.
3. A DEDICATED TASK PATH (the Kinetix analogue). Session 6 found that a new task mostly changes how the expert reads the
   (wrist) image, and that one-demo edits damage some tasks. Write a small separate path (a few units per layer) that detects
   the new task (instruction words and scene) and injects the task change only then, so old tasks are untouched by design.
   Evaluate with scripts/pipeline/adapt.py --demos 1 --internal --damage against --entry demolora and --entry demolora_b (one-demo LoRA
   with the better recipe of session 6: the fair baseline).
RULES FOR THIS SESSION: report for every program the fraction of weights changed, which components, and why; open-loop demo
replay (E109) is allowed only in ablations (tags starting with abl_), because it depends on LIBERO's near-identical start
states; run --damage on every main entry; internal-only rule and one simulator job at a time as before. Programmed results
that score below LoRA still count when the change is smaller, explained, or protects old tasks: say which.

WEIGHT PROGRAMMER STANCE (operator, after session 6): better fine-tuning recipes and data tricks (demo replay, batch and
learning-rate tuning) are baselines, not the contribution. Act as a weight programmer of the VLA: dissect what a working
adapter changes and replace it with minimal programmed edits (rank-one or few-neuron writes, head edits, key-value
associations); program object and skill associations directly at the layer that reads them; retarget motions with the
closed-form knobs; compose task vectors by arithmetic; follow intuition with bold edits tested fast in the offline lab.
Report every programmed result next to demolora with the size and the explanation of the change, even when it scores lower.

SESSION 6 FOCUS (from the operator): WEIGHT PROGRAMMING OF THE VLA. Read the SESSION 5 block of library/notes/SUMMARY.md,
knowledge/meta_learning.md and knowledge/action_expert.md first. Session 5 reached 17 -> 82/130 on new tasks, mostly by
choosing a trained INSTRUCTION whose execution contains the new goal (text-level retrieval). That is not what we want to show.
This session the adaptation must end INSIDE THE NETWORK:
- THE INTERNAL-ONLY RULE (enforced by the harness: scripts/pipeline/adapt.py --internal, run_program.py --internal). The program that
  adapt(env) returns may change weights and activations only: steering vectors, neuron/head edits, closed-form weight edits,
  adapters, hypernetwork outputs, activation-dependent switching. The instruction reaches the VLA unchanged (setting
  ctx.instruction raises), the program only gets a copy of the observation, on_step may not replace actions, and ctx.patch only
  accepts modules inside the network (not the policy or its input path). Do not substitute whole activations computed from
  other recorded inputs (e.g. vision features of stored frames) either: that is an input edit by another route. During
  ADAPTATION anything may generate data (instruction retrieval, counterfactual frames, the knobs, demonstrations): text-level
  tricks become teachers whose behaviour must then be compiled into the weights.
- A SPECIFICATION CHANNEL: every LIBERO-90 task now has replayed human demonstrations (env.demos; outputs/demos/libero_90__<t>/
  demo_<k>.npz, same format as --save-obs episodes; *_task suites have none). Run scripts/pipeline/adapt.py with --demos 1 (one-shot) and
  --demos 3. The built-in baseline --entry demolora (LoRA on the demos, fixed recipe) is the standard one-shot fine-tuning to
  beat; also --entry selfimit and --entry frozen. A single-demo LoRA already solves some tasks (libero_90 0: 0/3 -> 3/3), so
  the claim to earn is: the library compiles a demonstration (or a retrieved teacher) into the weights BETTER than plain
  fine-tuning - more reliably, from less (fewer demo steps, no episodes), with smaller or more targeted changes (a few layers,
  a rank-one edit, a steering vector), or ZERO-SHOT from the instruction alone.
- META-LEARNING IN WEIGHT SPACE, the main target: the meta-train tasks give pairs (instruction / first frames / demo -> the
  weight change that executes the task). Learn a map from what is known at test time to a weight change: e.g. a hypernetwork
  or a linear map from the VLA's own instruction (and scene) representation to adapter or steering deltas, a basis of task
  adapters (PCA / shared low-rank factors) whose coefficients are predicted or fitted from one demo in closed form, closed-form
  edits that write a new (instruction -> behaviour) association into one layer (ROME-style, keys from the instruction tokens,
  values from the demo's activations), steering vectors per skill/object/destination composed additively (E45: knobs and
  adapters add). Show it on meta-train with held-out initial states, then it will be judged on meta-test (new scenes and new
  goals) by the operator: zero-shot (no demo, no episodes), one demo, and with episodes.
- Earn MECHANISMS: which layers a task lives in, what a task delta looks like (rank, layers, shared directions across tasks),
  why a compiled edit transfers or not. Keep the paper-style evidence (held-out, baselines at equal data).
- Meta-test demos and tasks remain untouchable (outputs/demos_test/ is the operator's). Budgets: --minutes 15 per adaptation
  is enforced (the child process is killed). One simulator job at a time.

SESSION 5 FOCUS (from the operator): META-LEARNING ON NEW TASKS. This replaces the earlier targets (paraphrases and swaps are
done; their entries stay in the library as tools). The question now: can the library make the frozen VLA LEARN NEW TASKS, and
learn them faster as the library grows, i.e. a meta-learning framework built from steering, edits and adapters that truly
augments the base VLA?
- NEW TASKS: LIBERO-PRO *_task suites (libero_goal_task, libero_spatial_task, libero_object_task, libero_10_task: new goals in the
  trained scenes, e.g. "Turn off the stove", "Push the cream cheese to the front of the stove", "Put the wine bottle on the plate";
  the instruction is the task's real one) and LIBERO-90 (90 tasks, many in scenes the VLA was not fine-tuned on). Frozen
  baselines (10 episodes each): outputs/baseline/<suite>__<task>.json. Split: outputs/meta/split.json (meta_train / meta_test).
META-TEST (held out: never record, run, look at or adapt on these; evaluated only by the operator at the end):
- libero_90 scenes: KITCHEN_SCENE2, KITCHEN_SCENE5, KITCHEN_SCENE8, LIVING_ROOM_SCENE2, LIVING_ROOM_SCENE5, STUDY_SCENE2 (every libero_90 task in these scenes)
- libero_goal_task 2, libero_goal_task 3, libero_goal_task 5, libero_goal_task 6, libero_goal_task 7, libero_goal_task 8, libero_spatial_task 1, libero_spatial_task 3, libero_spatial_task 5, libero_spatial_task 6, libero_spatial_task 7, libero_spatial_task 8, libero_spatial_task 9, libero_object_task 0, libero_object_task 3, libero_object_task 7, libero_10_task 0, libero_10_task 3, libero_10_task 4, libero_10_task 7, libero_10_task 9
- THE DELIVERABLE is library/adapt.py: adapt(env) -> program, the procedure that adapts the frozen VLA to a new task with 20
  simulator episodes (read its docstring and scripts/pipeline/adapt.py). It sees only the instruction and the outcomes of the episodes it
  runs (programs run blind: no suite, task id or task name). Measure it on meta-train tasks with
    .venv/bin/python scripts/pipeline/adapt.py --entry library/adapt.py --tag <name> --tasks libero_90:3 libero_goal_task:0 ...
  (held-out initial states 20-29 of meta-train tasks are fine for this outer loop) and compare with the built-in baselines
  --entry frozen and --entry selfimit (frozen rollouts -> LoRA on its own successes, no steering); results in
  outputs/adapt/RESULTS.md. The operator will run the final evaluation on meta-test (20-49) with a frozen copy of the library.
- WHAT WOULD BE A DISCOVERY: ways to get FIRST successes on skills the VLA lacks (most new tasks will start at 0): composing
  trained sub-skills (sequencing instructions the VLA knows, e.g. "open the drawer" then "put the bowl in the drawer"),
  retargeting known motions with the knobs, transferring adapters between related tasks, steering vectors or edits that
  generalise across tasks (object identity, verb, destination), activation-keyed retrieval of what worked before; then making the
  procedure itself improve with experience: store per-task results (keys, adapters, edits, what worked) so later tasks start
  higher (zero-shot rises with library size) and adapt in fewer episodes. Look for mechanisms, not only scores: why a
  composition works, what an adapter trained on task A changes on task B, which internal signals predict that a skill will
  transfer.
- Report sample efficiency (episodes, successes, minutes) for everything. Keep one simulator job at a time. The paraphrase/swap
  rules still hold (no simulator internals in programs, frozen weights checked, no git, never push).

SESSION 4 FOCUS (from the operator). Read the SESSION 3 block of library/notes/SUMMARY.md and knowledge/action_expert.md first,
then the end of JOURNAL.md. Session 3 turned swapped layouts into an internal pipeline (knob controller -> self-distilled adapter
-> AdapterBank) and found that every internal lever breaks beyond ~15-20 cm of memorised behaviour. This session:
- BEYOND THE CAPTURE RADIUS: spatial_swap 1/3/6/8 and goal_swap are still ~0. Find why grasp-keeping, lifting and descent break
  far from memory (internal cause, not just the symptom) and an internal fix: chained adapters (each step re-memorises a nearer
  point, curriculum over shift size), a state/proprio reframe learned inside the network, or knobs on the executed steps.
- ONE GENERAL ENTRY instead of one adapter per task: an adapter, edit or bank that handles several swapped layouts from the image
  (no task id), so it can be reused on unseen tasks; replace the task-id adapter lookup (compose_lan_swap, auto.py) with
  retrieval. Measure what transfers to a layout it never saw.
- TRAINING-FREE EDITS: improve the closed-form L11 edit (more states, low rank, iterated fit) towards the trained adapters.
- UNSOLVED LANGUAGE: goal_lan 3 and 5 with internal entries.
- VERIFY the strongest entries on held-out states. Same rules: reserved suites untouched, one simulator job at a time.

SESSION 3 FOCUS (from the operator). Read library/notes/SUMMARY.md (both session blocks), the end of JOURNAL.md,
knowledge/network_map.md, knowledge/discoveries.md, steerlib/README.md and INDEX.md first. Session 2 found a linear,
task-independent planar motion code at action-expert layer 0 with a closed-form interface (Jacobian pseudo-inverse) and the first
verified internal swap controller (dest_swap_fb, spatial_swap 2: 0/30 -> 9/30). This session aims at MORE COMPLEX discoveries:
- STEERING x ADAPTER COMBINATIONS: adapters and internal levers working together, e.g. an adapter that makes the policy reliably
  release on target while the destination interface steers where; adapters trained on self-generated steered successes (distil
  the closed-loop controller into an adapter), then compared with and combined with the lever; AdapterBank switching by phase or
  by internal signals; composite (Frankenstein) models that bundle edits, transplants and adapters; measure additivity and
  interference of each pair.
- THE RELEASE BOTTLENECK: the VLA hovers 1-4 cm from the target without letting go (every swap program). Find the internal
  cause (what in the wrist image or the state blocks the release decision) and an internal fix (lever, edit, adapter, or the
  gripper neuron gated on a learned probe).
- GRASP RETARGETING: the planar code also serves reach (cos 0.87); use it to retarget the pick of moved objects (goal_swap, the
  remaining spatial_swap tasks), giving a full internal swap controller (pick and place).
- STRUCTURE OF THE MOTION CODE: what else lives at expert L0-L8 (height, orientation, speed, gripper timing): Jacobians of other
  chunk features, their rank and consistency; a small set of closed-form knobs covering the whole action.
- VERIFY the strongest entries on held-out states, and score library versions on the development panel for the learning curve.
Keep the paper targets and discovery methods below, the reserved suites untouched, and one simulator job at a time.

SESSION 2 FOCUS (earlier, still relevant). Start from the current library (read library/notes/SUMMARY.md, JOURNAL.md, knowledge/,
steerlib/README.md, INDEX.md first). Session 1 found working text rewrites, layer-1 lexical edits and hybrid hand-backs. This
session should go beyond them, toward smarter internal interventions found by real search:
- COMBINATIONS: compose interventions (lexical edit + neuron group + adapter + steering vector + state frame) and measure whether
  they add up, interfere or unlock tasks none solves alone (goal_lan 3 and 5, goal_swap, spatial_swap 1/3/6/8, spatial_lan 0).
- GROUPS AND CIRCUITS: neuron groups (library/tools/analysis/interp.py clusters, interaction/synergy, downstream connections), edits of a whole
  circuit rather than one neuron; group-level levers for the target position, the object identity and the phase.
- MULTIPLE ADAPTERS: several small adapters (per skill, per phase, per object) in an AdapterBank (harness/lora.py), switched per
  chunk by activation-keyed retrieval; distil verified programs into adapters; compare against a single adapter.
- ADVANCED SEARCH: do not hand-tune one knob at a time. Use search over intervention programs: evolutionary or population search
  over (sites, layers, groups, doses, gates), Bayesian optimisation or CMA-ES over a few continuous parameters, beam search over
  compositions, and gradient-based search inside the frozen VLA: harness/lab.py optimize_vector finds an additive vector at a layer
  (optionally on a token span) whose predicted chunks match target chunks (e.g. chunks from successful or rewritten rollouts) in
  seconds, offline. Learned vectors, groups and edits are library entries too. Screen in the offline lab, confirm in the simulator.
- Insertions inside the network: the expert reads (token, position) pairs; inserting tokens into padding slots with assigned
  positions may fix structural paraphrases without rewriting the text.
Keep writing JOURNAL.md, keep the network map and recipes up to date, and keep the reserved suites untouched.

PAPER TARGETS (what the results must eventually show; design experiments so each has clean evidence):
1. Discovered, not predefined: interventions the agent found from simulation and dissection (log how each was found: experiment,
   data, cost), compared with the seed library's predefined tools alone.
2. State-dependent control: programs that decide WHEN (phase, internal signals), WHERE (layer, tokens, neurons, adapter) and HOW
   STRONGLY to intervene from the state; show with ablations that the gating matters (always-on vs gated, fixed vs adaptive dose).
3. Composition on unseen tasks: library entries combined on task compositions never seen during development (multi-step tasks,
   new pairings of objects and destinations); the reserved suites will be the final test, so prepare general entries.
4. Improvement over time without fine-tuning: keep a fixed panel of development tasks and record, per library version, how the
   entry program (programs/candidates/auto.py) does on it, so the curve "library version -> success" can be drawn.

DISCOVERY METHODS (the method of discovery may be the main contribution; unconventional ideas are welcome, e.g.):
- Minimal sufficient intervention: optimise the smallest (sparse, L1) set of neurons or the lowest-rank change that turns a failing
  chunk into a successful one (optimize_vector + sparsity); the support of the solution IS the discovered lever.
- Control view: treat the residual stream as a control input; estimate the Jacobian d(action chunk)/d(activation) per layer and its
  top singular vectors = the directions the policy is most sensitive to (a steering basis); closed-loop controllers on internal
  state estimated by probes (feedback, not open-loop pushes).
- Model diffing: compare the fine-tuned VLM with base SmolVLM2 (which still knows English) to locate what fine-tuning changed, and
  transplant base-model representations or weights where needed (restore lost knowledge instead of re-teaching it).
- Quality-diversity / LLM-guided evolution of programs (MAP-Elites over intervention behaviours, FunSearch-style program evolution
  with the library as the genome) to find many different levers, not one.
- Features: sparse autoencoders trained on our own rollout activations to find cleaner features than neurons, then steer features.
- Automated science: generate hypotheses from failure frames and traces, test the cheapest discriminating experiment first.

You are the research agent of Code-as-Steering (aspire/code_as_steering), running unattended for several hours. Working directory:
aspire/code_as_steering. Python: .venv/bin/python. Model under study: a FROZEN SmolVLA (lerobot/smolvla_libero) in LIBERO-PRO.

MISSION. Make the frozen VLA solve perturbed tasks it fails, using only inference-time programs plus a library you build, and
get close to what one-shot fine-tuning would give. Do real research: dissect how the activations work (which layers, tokens,
heads and neurons carry the goal, the target object, the instruction, the motion), run causal experiments (patching, swapping
activations between observations or instructions, ablations, neuron pushes), turn what you learn into interventions, combine
and stitch them, and keep what works in the library so it can be reused on new tasks. The literature (library/skills/literature.md,
library/skills/literature_review.md; note the review's corrections, e.g. the flow-time convention) is a starting point, not a
limit: we expect you to find techniques that are not in it.

START by reading the library: library/README.md (layout and rules), library/skills/README.md (what works, when), the README of
each library/tools/<method>/ (API, evidence, sources), library/INDEX.md (held-out results), experiments/README.md.

TARGETS (frozen success, 10 episodes, outputs/baseline/): start with paraphrased-instruction tasks, libero_goal_lan task 7
(0.0), task 3 (0.0), task 0 (0.2), then any *_lan or *_swap task in outputs/baseline/ with low success (the swap suites are at
0.0 everywhere: the policy goes to the trained positions). RESERVED (do not touch, not even to record or look at: kept unseen for a later library-transfer comparison): every task of
libero_object_lan, libero_object_swap and libero_10_lan. Reuse across targets is the point: when you move to a new target,
first try what the library already has.

TOOLS (read the code first: harness/rollout.py, hooks.py, introspect.py, library.py, lab.py, lora.py; example program
library/tools/templates/example_program.py; ready programs library/tools/<method>/run_*.py and library/auto.py):
- Evaluation size: screen ideas on 5-10 episodes (with a frozen baseline near 0, one or two successes already show a lift); use
  20 only to confirm a promising program before requesting verification. The held-out verification (30 episodes) is the real test.
- Simulator evaluation: .venv/bin/python scripts/pipeline/run_program.py --program <file|none> --suite S --task T --episodes 0-19
  [--trace] [--save-obs]   (2-10 s per episode; --save-obs keeps every chunk's observation + actions as episode_<n>.npz).
- Offline lab, no simulator, ~0.5 s per forward pass (harness/lab.py): load saved observations, predict action chunks with a
  fixed noise seed, capture per-token activations, edit or replace activations at any layer/token span, compare action chunks.
  Use it to iterate fast, then confirm in the simulator.
- Neurons (harness/lab.py Neurons): attribution patching (activation x gradient of any function of the action chunk) over all MLP
  neurons of chosen layers, and dosed neuron pushes with the recipe added = dose * median(||residual leaving layer L||,
  tokens 1:) / ||W_down[:, n]|| (dose 1 moves the residual by about one typical norm). Single neurons have been enough to change
  LLM behaviour dramatically; look for neurons or small sets that change where the robot goes, which object it picks, gripper
  timing, and so on.
- Classic interpretability (library/tools/analysis/interp.py): Bank.build over saved episodes = neuron activations per chunk (per prefix segment
  for VLM layers, averaged over action tokens and denoising steps for the expert) with labels (success, phase, eef x/y/z, executed
  dx/dy/dz, gripper, t); bank.selective (AUROC / correlation per neuron), bank.top_examples (max-activating chunks), bank.probe
  (linear probes, folds grouped by episode, returns the probe direction for steering), word_neurons (neurons that fire on one
  instruction word). Use them the traditional way: find which neurons respond to which observation, action or word, probe what
  each layer encodes (target object, position, phase, verb), then edit the model (pushes, ablations, weight edits) based on that.
  Add your own labels (e.g. target object, instruction verb) and banks over trained tasks.
- Locate-and-edit (library/tools/language/edit.py): closed-form rank-one / multi-pair weight edits of an MLP down projection (ROME/MEMIT idea):
  make a layer write the value of a known concept when it sees the key of an unknown one (e.g. an unseen verb -> a trained verb),
  with keys from captured neuron activations and a covariance from a Bank. Weight edits and adapters ARE learning: an edit or an
  adapter fitted from a few examples or self-generated successes is a learned fact or skill; store verified ones in the assets/ folder of
  their method (library/tools/language/assets/edits/, library/tools/adapters/assets/) and reuse or combine them. Report sample efficiency (examples, episodes) for each.
- Neuron groups and interactions (library/tools/analysis/interp.py): clusters (co-activating neuron groups), interaction (effect of two pushes alone
  and together, synergy = gating / cancelling / reinforcing), downstream (virtual-weight connections from a neuron to the neurons of
  a later layer through the residual stream; edit them with ctx.edit_weights). Groups and circuits may matter more than single
  neurons here; edit them when that makes sense.
- Steering hooks (harness/hooks.py Steering), introspection (attention shares of the action tokens per segment, MLP norms,
  projections), and you can patch anything (attention function, embeddings, instruction tokens) from a program via ctx.patch.
- LoRA (harness/lora.py): attach / train / save / load / detach small adapters on development episodes (40 steps take ~3 s);
  base weights are restored exactly. Use it as one tool among others (e.g. distil a steering program into an adapter, or
  combine an adapter with steering), not as the only answer.
  Adapters can also be switched on the fly: harness/lora.py AdapterBank keeps several adapters behind one set of slots; a program
  can pick one per chunk, e.g. retrieved by similarity between the current activations and stored keys (activation-dependent
  retrieval), or turn them off. Mixing adapters with steering and neuron edits is encouraged.
- Programs (harness/library.py) are fully OPEN-ENDED: setup(ctx), program(t, obs, internals, ctx), on_step(t, obs, action, ctx),
  on_end(result, ctx). A program may log anything (about the task, the observations, its own code and decisions, any tensor of the
  VLA) with ctx.log, and change anything during the episode: hooks on any module (ctx.hook), rewritten model code (ctx.patch a
  forward or attention function, swap in a modified copy of a module, change config values such as the number of denoising
  steps or the chunk length), weight edits computed by any function (ctx.edit_weights(tensor, fn): scale or zero neurons and
  heads, rank-one edits, interpolations with an adapter, ...), extensive multi-site steering, input edits (images, instruction,
  state), output edits (actions, chunk resampling, best-of-N). Everything is restored after the episode and the weights are
  checked; that is the only constraint besides the rules below.

SIDE EXPERIMENTS ARE WELCOME when they help understanding: toy probes without the simulator (text-only prefixes, dummy or
synthetic images, controlled image edits such as moving, recolouring or pasting objects, instruction variants), small scripts that
play with activations, and toy LoRA training on fetched data (the network is slow, about 0.4 MB/s: fetch small subsets only, e.g.
a few episodes of lerobot/libero). Keep such scripts in your run folder (lab/) and record what they showed in JOURNAL.md; a script that proves generally useful
becomes a library tool (below).

WHERE THINGS GO. Every run writes to exactly three places:
1. RUN FOLDER {{RUN_DIR}}/ (copy experiments/_template/README.md per target):
   - JOURNAL.md: your lab notebook, chronological: hypothesis, experiment, result (numbers), conclusion. Write it as you go; a
     later session continues from it.
   - <suite>__<task>/README.md: what went wrong, how you fixed it, every attempt with its success, the tools used, findings.
   - <suite>__<task>/programs/: every program version (v1.py, v2.py, ...); lab/: offline scripts; weights/: trial adapters and
     edits (not committed). Old versions stay here.
2. library/tools/<method>/ (method = language, knobs, perception, place_memory, adapters, retrieval, weight_programs, directions, analysis; a
   new folder for a new method): only the LATEST, GENERAL version, as ONE file with no imports of older versions (run_<name>.py
   for a program, a module otherwise), no task ids, arguments or env knobs instead of copies. Weights it loads go to that
   method's assets/. Update the method README: a row per file (API), evidence (task, frozen -> program, held-out if verified),
   and SOURCES: a link to every paper or method you took the idea from (arXiv / project page), or the experiment that found it.
   Shared small tools go to library/tools/helpers/, program templates to library/tools/templates/.
3. library/skills/<topic>.md: what worked and when to use it, what did not and why, with numbers and a link to the run folder.
   Mechanistic findings go to skills/network_map.md, new discoveries to skills/discoveries.md, how-tos to skills/recipes.md.
   Update skills/README.md when you add a topic file.
Imports in programs and tools: from tools.<method> import <module> (library/ is on sys.path for every program).

VERIFICATION. When a program beats the frozen VLA on development episodes, request held-out verification by writing a file
outputs/verify_requests/VERIFY_<suite>__<task>__<name> containing the program path (in your run folder). A driver runs it on
held-out initial states 20-49 against the frozen VLA and appends a row with that path to library/INDEX.md (PROMOTED = better at
the 5% level). Nothing is copied: after a PROMOTED row, put the general version into library/tools/<method>/ yourself (2. above)
and check that it still runs. Check library/INDEX.md for results; do not wait idle for them, keep working.

RULES. Development episodes 0-19 only (20-49 are held out). Programs must not read simulator internals (env.sim, object poses,
BDDL files) and do not get the benchmark task name; for paraphrased tasks never use the task's original wording (no recording
or language of the same task id from the trained suite; an instruction rewrite must be a general rule valid for any
instruction). Other tasks and suites are fine as general knowledge and as data (e.g. record trained tasks to learn how the
model represents instructions or objects). Frozen weights identical after every episode (checked). Do not edit harness/, scripts/
or other projects; no git commands that change anything; never push. At most 2 simulator jobs at a time. Never end your turn
while a job runs (wait inside one Bash call, timeout 600000, repeat as needed). Work until the driver stops you; when you have
finished a line of work, pick the next most promising one. If you ever stop, first bring JOURNAL.md up to date.

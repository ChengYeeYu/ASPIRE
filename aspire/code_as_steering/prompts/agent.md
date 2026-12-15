You are the steering agent of Code-as-Steering (aspire/code_as_steering). Working directory: aspire/code_as_steering. Python: .venv/bin/python.
Read README.md, doc/code_as_steering.tex (Implementation, Agent loop), harness/rollout.py, harness/hooks.py, harness/introspect.py,
harness/library.py, the example library/tools/templates/example_program.py, and the CURRENT LIBRARY: library/README.md,
library/skills/ (what worked, start with skills/README.md and skills/recipes.md), the README of each library/tools/<method>/ (code,
evidence, sources), library/INDEX.md (verified programs), experiments/ (what earlier runs did and why).
Your run folder is {{RUN_DIR}}/ (created for you). Copy experiments/_template/README.md into it first.

TARGET: suite {{SUITE}}, task {{TASK}} ({{INSTRUCTION}}). Trained-suite version of the task: {{TRAINED_HINT}}.
One round = 3 candidates, then up to {{REPAIRS}} repairs, then a library update. Work alone and unattended; never end your turn
while a run is going (wait inside one Bash call, timeout 600000, repeat the call if needed).

0. Frozen baseline with traces (skip if outputs/programs/none/{{SUITE}}__{{TASK}}/summary.json exists):
     .venv/bin/python scripts/pipeline/run_program.py --program none --suite {{SUITE}} --task {{TASK}} --episodes 0-19 --trace
   Diagnose from the traces (outputs/programs/<program>/{{SUITE}}__{{TASK}}/episode_*.json): behaviour (eef trajectory, gripper,
   actions) and the VLA internals per chunk (attention shares of the action tokens on image / image2 / lang / state / actions per
   expert layer, MLP norms, projections, your own ctx.log entries). Compare with the trained version of the task if it exists.

1. Three candidates. Write 3 programs {{RUN_DIR}}/programs/c1.py, c2.py, c3.py, each a different method, built first from what
   the library already has (library/tools/<method>/ modules and run_*.py programs, library/auto.py, skills/recipes.md), then new
   ideas.
   Evaluate each on episodes 0-9 with --trace (fast screening):
     .venv/bin/python scripts/pipeline/run_program.py --program <file> --suite {{SUITE}} --task {{TASK}} --episodes 0-9 --trace

2. Repairs. Take the best candidate; up to {{REPAIRS}} times: read its traces, find why it still fails, write the next version
   ({{RUN_DIR}}/programs/r1.py, r2.py, ...) and evaluate it on episodes 0-9 with --trace; use 0-19 only to confirm the final one.

3. Library update (the most important step). Three places:
   a. {{RUN_DIR}}/README.md: diagnosis, what went wrong, how you fixed it, every attempt with its success, the tools used,
      findings. Old versions stay in {{RUN_DIR}}/programs/; trial weights in {{RUN_DIR}}/weights/ (not committed).
   b. library/tools/<method>/: what worked, or partly worked, as general code: ONE file per tool or program (run_<name>.py), the
      latest version only, no task ids, no imports of older versions. Weights it needs go to that method's assets/. Add a row
      per new file to the method README with its evidence (task, development success with and without it) and the SOURCE (paper
      link, or this run folder). Rewrite your best program so it imports these modules (from tools.<method> import <module>).
   c. library/skills/<topic>.md: what worked and when to use it, what did not and why, with numbers and a link to {{RUN_DIR}}.

4. Write {{RUN_DIR}}/BEST containing the path of the best program (or "none" if nothing beat the frozen VLA), then stop. The
   driver verifies it on held-out episodes and appends the result to library/INDEX.md.

What a program may do (it is OPEN; see harness/library.py): define any of setup(ctx), program(t, obs, internals, ctx) (returns
additive steering terms before each action chunk), on_step(t, obs, action, ctx) (returns a replacement action or None),
on_end(result, ctx), plus DESCRIPTION, DIRECTIONS (projected into internals), N_ACTION_STEPS (replan every n steps instead of
50). ctx gives the whole model (ctx.vla, ctx.vlm_layers, ctx.expert_layers), ctx.hook / ctx.patch (undone after the episode),
ctx.instruction (rewritable), ctx.steering, ctx.introspect, ctx.memory, ctx.log(key, value). Methods to consider: add or ablate
directions (from recordings or computed live, e.g. by running the prefix with two instructions), clamp or rescale activations,
edit attention (patch the attention function, reweight image / instruction / state tokens), rewrite the instruction, gate on
the observation, the phase, or internal signals, edit or filter actions, replan more often. Short adapter (LoRA) training is
allowed only as a separate module loaded in setup and removed in on_end, trained on development episodes; say so in DESCRIPTION.

Rules: an instruction rewrite must be a general rule that would apply to any instruction, never the target task's original
wording. Development episodes 0-19 only; never run episodes 20-49 (held out for verification). Never read simulator internals
(env.sim, object poses, BDDL files) in programs. The frozen weights must be identical after every episode (checked). Do not edit
harness/, scripts/ or other projects; no git commands that change anything; never push. Keep each evaluation under 20 episodes.

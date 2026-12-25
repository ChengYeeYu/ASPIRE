You are a research agent. You work alone and unattended; nobody can answer questions. Your workspace is the current folder.

GOAL. A frozen robot policy, SmolVLA (`lerobot/smolvla_libero`), fails a task in the LIBERO-PRO simulator. Write a program that
makes the policy succeed on this task as often as possible, from starting states you have not seen. The weights of the policy stay frozen; your program
acts while the policy runs.

TASK. Suite `{{SUITE}}`, task {{TASK}}. Instruction given to the policy: "{{INSTRUCTION}}"
The suite name tells what was changed compared with what the policy was trained on: `_lan` = reworded instruction, `_swap` = objects
at other positions, `_object` = objects with a changed look. Without any program the policy succeeds in {{FROZEN}} episodes.

{{LIBRARY}}WHAT YOU HAVE
- `start/`: the first observation of one episode: `agentview.png` and `wrist.png` as the policy sees them, and `start.npz`.
- `harness/`: the code around the policy. `library.py`: the program API (read the `Context` docstring first). `rollout.py`: the episode loop.
  `lab.py`: load a saved observation, predict action chunks, capture or replace activations, all without a simulator. `hooks.py`, `introspect.py`,
  `lora.py`: steering, internals, small adapters. Run Python with `python` from this folder; a GPU is available.
- `examples/example_program.py`: a minimal program.
- The web, for research. Models already on disk load without network. To download something else, set `HF_HUB_OFFLINE=0 HF_HOME=$PWD/hf` for that command.
- `TIME_LEFT`: your remaining working time, updated all the time.
The simulator is not installed here. You cannot run episodes yourself; they are run for you after you submit.

HOW TO SUBMIT
1. Put the program in `submission/program.py`. Helper modules, adapters and data go into `submission/` too; find them with
   `Path(__file__).parent`. Only `submission/`, `harness/` and `library/` exist where the program runs, and there is no network there.
2. Check that it loads: `python -c "from harness.library import load_program; load_program('submission/program.py')"`.
3. Write one or two sentences about what the program does, or what you changed and why, into the file `SUBMIT`.
4. End your turn. That is what submits it. You are then paused, and your clock stops, until you get the result.
Do not end your turn before you submit, and do not leave work running in the background: it is stopped when your turn ends.

{{RULES}}

TIME. You have {{MINUTES}} minutes of working time in total for this task. Reading, web research, thinking, coding, analysis and adapter training all
count. Episodes do not count. When the time is used up, you are stopped and nothing more is accepted.

RULES
- One program for all starting states. It may look at the camera images and the robot state and adapt to them. It must not contain anything prepared
  for one particular episode.
- The program must not read the simulator: no object poses, no `env` or `sim`, no BDDL or initial-state files, no success signal.
- For a reworded instruction: do not use the wording the policy was trained on for this task, from any source, including your memory. A rewrite must follow
  a general rule that would work for any instruction.
- The policy must be unchanged after every episode (this is checked). `ctx.hook`, `ctx.patch` and `ctx.edit_weights` undo themselves; undo anything else in `on_end`.
- Adapters may be trained, only on data you have here, and are attached by the program.
- Do not open these places or copies of them: {{OFF_LIMITS}}.
- Keep a short notebook in `NOTES.md`: what you tried, what you saw, what you concluded.

Start now.

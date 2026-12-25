# Skill library ablation

Does a library of skills help a coding agent make a frozen robot policy (SmolVLA) solve LIBERO-PRO tasks it fails? The same agent works on each
task twice, in two separate sessions: once with `library/`, once with an empty one.

Branches `ablation-lib` and `ablation-nolib` are identical except for `library/`.

```
harness/     program API, episode loop, offline lab, steering, adapters
library/     skills and tools (empty on ablation-nolib)
examples/    a minimal program
prompts/     what the agent is told
scripts/     config.json (all limits), session.py (control script), sandbox.py, evaluate.py, and the steps around the sessions
tc1/         SLURM jobs
tests/       tests without GPU, simulator or Claude
```

## Rules (scripts/config.json)

| | Ablation task | Held-out task |
|---|---|---|
| Agent working time | 90 min | 90 min, first program within 30 min |
| Fixes | up to 5 | up to 3 |
| Practice | 10 episodes per program (states 0-9), stop at 9/10 | the same, but the last fix is not practised |
| Tested on states 20-49 | best program so far after 0, 1, 3, 5 fixes | the program after 0, 1, 3 fixes |

The agent submits by ending its turn. Its process is gone while the episodes run, so practice costs no working time and gives no extra thinking time.

## Order (on the TC1 head node, in `~/ASPIRE-steer/aspire/code_as_steering`, on either branch)

```bash
git fetch origin && git checkout ablation-lib && mkdir -p logs
sbatch tc1/01_preflight.sh           # every line must say PASS
sbatch tc1/02_baselines.sh           # 40 tasks x 10 episodes; prints the table
PY=.venv/bin/python
$PY scripts/pick_tasks.py --min-original 0.4 --max-perturbed 0.2            # look; add --write to fix the choice
RUN=dry PHASE=ablation ARM=nolib SUITE=libero_10_lan TASK=1 FROZEN=0/10 sbatch tc1/03_session.sh     # dry runs
RUN=dry PHASE=heldout  ARM=nolib SUITE=libero_10_lan TASK=1 FROZEN=0/10 sbatch tc1/03_session.sh
$PY scripts/plan.py                  # progress of the main run and the exact next command; repeat after every job
```

`plan.py` leads through 12 sessions, the merge of the lessons after the ablation tasks, and the held-out tests with audit and report.
A job that ends with `EXIT 75` is unfinished: submit the same command again. It continues with the time and fixes that were left.

Everything is in `~/ablation/`: `runs/<run>/<session>/` (state.json, events.jsonl, attempts, lessons), `packed/`, `heldout/`, `report/`.

## Separation of the arms

- A session runs from a plain export of its branch, in a sandbox that shows only its own folder, the Python environment and the model cache.
- The agent's sandbox has no simulator. The evaluation sandbox has no network.
- Each session works on its own copy of the library. Changes to it (such as caches) never reach the original.
- On reworded-instruction tasks, the task's own trained wording is replaced by "hidden" in that copy.
- `scripts/audit.py` searches the session logs afterwards.

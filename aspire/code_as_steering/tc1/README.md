# Code-as-Steering on TC1 (NTU CCDS GPU cluster)

QoS `normal`: 1 GPU (V100), 20 CPUs, 64 GB, 2 jobs, 6 h wall. No compute on the head node.

## Layout

The sim work stays in `~/ASPIRE` on branch `ChengYeeYu`. The steer work runs from a second checkout of the same repo
(a git worktree) on branch `ChengYeeYu-exp0`:

```
~/ASPIRE/aspire/sim/.venv-libero     sim env (cu126), built by aspire/sim/scripts/tc1/setup/02_install.sh
~/ASPIRE-steer/aspire/code_as_steering/.venv    steer env = a copy of it + lerobot[smolvla] 0.6.1 + peft   (tc1/01_install.sh)
```

## One-time setup (head node)

```bash
cd ~/ASPIRE && git fetch origin && git worktree add ~/ASPIRE-steer ChengYeeYu-exp0
cd ~/ASPIRE-steer/aspire/code_as_steering && mkdir -p logs
```

Later updates: `cd ~/ASPIRE-steer && git pull`. The folder was `aspire/steer` before 2026-12-15: an old `.venv` there is not
moved by git; run `tc1/01_install.sh` again (venv scripts hold absolute paths) and delete `~/ASPIRE-steer/aspire/steer`.

## Jobs

| Script | GPU | Purpose |
|---|---|---|
| `tc1/01_install.sh` | no | Copy the sim env, add lerobot + peft (cu126 torch kept), download SmolVLA weights. |
| `tc1/02_smoke.sh` | yes | Frozen VLA vs `run_canon` on `libero_goal_lan` 7, episodes 0-4 (~15 min). |
| `tc1/03_regression.sh` | yes | `library/auto.py` on `libero_spatial_swap` 2 and `libero_spatial_lan` 7, episodes 0-9; `VERIFY=1` adds a held-out run. |
| `tc1/04_compare_prep.sh` | yes | Library-transfer comparison, prep: claude/tmux preflight, library snapshot, frozen baseline on the 3 reserved suites (`libero_10_lan`, `libero_object_lan`, `libero_object_swap`) and their trained suites (episodes 0-4), leak check, one target per suite -> `outputs/compare_targets.txt`. |
| `tc1/05_compare_arm.sh` | yes | One arm (`ARM=seed` or `ARM=library`) of the comparison: the research agent works `HOURS` (5) on the targets; held-out verification of what it submits. |
| `tc1/submit_compare.sh` | - | Queues the comparison: prep -> group A seed -> A library -> group B library -> B seed (2 tasks per perturbation type, 3 per group). Run with `bash`, not `sbatch`. |

```bash
sbatch tc1/01_install.sh            # then: tail -f logs/output_steer-install_<id>.out
sbatch tc1/02_smoke.sh              # expect frozen ~0/5, run_canon ~5/5
sbatch tc1/03_regression.sh         # expect swap 2 >= 6/10, lan 7 >= 5/10 (results at the end of the .out log)
bash tc1/submit_compare.sh          # prep (<1 h) -> A seed -> A library -> B library -> B seed (6 h each), queued
# arms and results: ~/steer_compare/mixedA/ and mixedB/{seed,library}/ (library/INDEX.md, experiments/compare_lan10/JOURNAL.md, outputs/explore.log)
```

`tc1/constraints_tc1.txt` replaces `../constraints.txt` on TC1: exp0 pins cu128 wheels, the TC1 sim env uses cu126.

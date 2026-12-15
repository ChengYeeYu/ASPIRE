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

## Jobs

| Script | GPU | Purpose |
|---|---|---|
| `tc1/01_install.sh` | no | Copy the sim env, add lerobot + peft (cu126 torch kept), download SmolVLA weights. |
| `tc1/02_smoke.sh` | yes | Frozen VLA vs `canon_rewrite` on `libero_goal_lan` 7, episodes 0-4. |

```bash
sbatch tc1/01_install.sh            # then: tail -f logs/output_steer-install_<id>.out
sbatch tc1/02_smoke.sh              # expect frozen ~0/5, canon_rewrite ~5/5
```

`tc1/constraints_tc1.txt` replaces `../constraints.txt` on TC1: exp0 pins cu128 wheels, the TC1 sim env uses cu126.

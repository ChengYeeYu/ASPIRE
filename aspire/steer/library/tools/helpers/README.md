# tools/helpers: small shared helpers

| file | API | what |
|---|---|---|
| `gates.py` | `gripper_closed(obs)`, `phase(obs, memory)`, `attention_share(...)` | conditions for WHEN to intervene (gated 18/30 vs always-on 0/30) |
| `interventions.py` | `push(ctx, direction, layer, sigmas)`, `ablate`, `scale_output` | additive steering, ablation, rescaling through `ctx` (undone after the episode) |
| `frames.py` | CLI `frames.py out.png ep.npz ...` | grid of agentview frames of saved episodes |
| `tracesum.py` | CLI `tracesum.py outputs/programs/<prog>/<suite>__<task> [...]` | per-episode summary of a traced run (grasp, hold, end point) |
| `bg.sh` | `bg.sh <lab script> <log> [args]` | start an offline lab job in the background |
| `probe_instr.py` | program, env `INSTR="a \|\| b"` | run the frozen VLA on an instruction (or a sequence, switched on release/stall); screens candidate instructions |
| `probe_plan.py` | program, env `PLAN` / `PLANS` / `ADAPTERS` (JSON) | run a skill plan (`tools/retrieval/seqprog.py`) |

Imports: `from tools.helpers import gates, interventions`. Probe programs run with
`scripts/pipeline/run_program.py --program library/tools/helpers/probe_instr.py ...`.

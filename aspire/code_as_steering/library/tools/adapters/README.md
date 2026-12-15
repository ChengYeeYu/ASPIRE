# tools/adapters: self-distillation into LoRA adapters, and routing

**Problem it solves.** A steering program that succeeds sometimes (a "teacher") is turned into a small adapter that the VLA runs
alone, often better than the teacher. Routing switches the adapter on only for its own task, so old tasks are not damaged.

## Files

| file | API / CLI | what |
|---|---|---|
| `distil.py` | `python library/tools/adapters/distil.py --out NAME [--instr NEW] ep.npz ...` | rank-8 LoRA on expert q/v (300 steps) from successful episodes, optionally **relabelled** with a new instruction |
| `compile.py` | `python library/tools/adapters/compile.py --out DIR [--instr] [--steps --lr --accum --rank --targets] ep.npz ...` | episodes (demos and/or successes) → adapter + an internal-only program (from `tools/templates/adapter_program.py`) |
| `wspace.py` | `fit`, `fit_mt`, `score`, `demos`, `attach/attached` | the better training recipe (shuffled batches of 4, lr 1e-3, cosine): the baseline recipe underfits (E110) |
| `router.py` | `key(policy, obs, instr)`, `match(k, ref)` | the VLA's own instruction × scene key (VLM L2 language + agentview tokens of the first observation); attach only above threshold |
| `compile_route_key.py` | CLI | stored key + thresholds for a routed adapter (hard negatives = most similar library instructions) |

LoRA attach / train / detach itself lives in the harness: `harness/lora.py` (and `AdapterBank` for retrieval by key).

## Recipe (self-distillation)

1. Run an internal teacher (e.g. `tools/knobs/run_controller.py` (was dest_swap_kb)) with `--save-obs` on development episodes.
2. Distil its successes: `distil.py` (or `compile.py`). Every training action must be the VLA's own: program-written trajectories
   distil badly (hybrid data 2/10 vs 9/10, E57/E68).
3. Attach the adapter alone (`tools/adapters/run_adapter.py`, `STEER_ADAPTER=<name>`, 10-step replanning), optionally routed.
4. Iterate: pool the student's own successes and distil again (plateaus after 2-3 rounds).

## Evidence (held-out)

- spatial_swap 2: 28/30 from 6 teacher successes (teacher 18/30); 16/30 and 19/30 from **one** success; 17/30 with one layer
  (L11, 18.6k parameters).
- spatial_swap 5: 13 → 18 → 15/30 over rounds 2-4.
- Relabelled distillation teaches a new sentence: 9, 9, 6/10 vs frozen 0-1/10 (E96).
- One-demo LoRA always on: 35/60 on 6 new tasks but trained-task success 19 → 0-1/20 on four of six. **Routed**: 33/60 with
  damage 18.7/20 (frozen 19/20) (session 7).

**Limits.** Adapters memorise the destination per instruction (E52) and do not transfer across layouts unless switched on after
the lift (`skills/place_memory.md`). Summing two adapters' deltas overshoots (1/10).

Used by: `adapt.py`, `tools/adapters/adapt_routed.py`, `run_adapter.py`, known-layout adapters in `tools/place_memory/run_place_bank.py`.
Write-ups: [`skills/action_expert.md`](../../skills/action_expert.md), [`skills/meta_learning.md`](../../skills/meta_learning.md).

## Run programs

| program | what | env |
|---|---|---|
| `run_adapter.py` | attach a stored adapter from `assets/` (e.g. `kbdistil_swap2_expert`: spatial_swap 2 held-out 28/30) | `STEER_ADAPTER` |
| `adapt_routed.py` | adaptation entry: routed LoRA (`scripts/pipeline/adapt.py --entry library/tools/adapters/adapt_routed.py`) | — |

## Assets

`assets/kbdistil_*_expert.{pt,json}` (self-distilled known-layout adapters, also used by the place-memory bank),
`assets/learned/` (adapters stored by `skill_retrieval.py`). Place-memory adapters (`pm*`) are in `tools/place_memory/assets/`.

## Sources

- LoRA (Hu et al., 2021): https://arxiv.org/abs/2106.09685.
- Self-imitation learning (Oh et al., 2018): https://arxiv.org/abs/1806.05635. Distillation from the policy's own successes is the
  same idea.
- Routing / adapter selection: LoraHub (Huang et al., 2023): https://arxiv.org/abs/2307.13269.
- Adapter generation from a description: Text-to-LoRA (Charakorn et al., 2025): https://arxiv.org/abs/2506.06105.
- Own findings: E50-E69 (session 3), E96-E97 (session 5), E110 (session 6), routed LoRA (session 7).

All paper links here were added during the 2026-12-15 restructure; check them before citing.

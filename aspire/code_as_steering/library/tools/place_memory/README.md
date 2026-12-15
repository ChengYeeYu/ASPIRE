# tools/place_memory: placing on swapped layouts

**Problem it solves.** On `*_swap` tasks the destination (e.g. the plate) has moved. The frozen VLA picks fine but carries the
object to the TRAINED spot. A place memory is a small LoRA adapter, self-distilled from the policy's own successes at one plate
spot, that knows how to place there. The bank picks the right memory from the policy's own activations (no task id, no
simulator state) and switches it on only after the grasp and lift.

How `run_place_bank.py` decides, on the first frame:
1. **Where is the plate.** SigLIP patch features at each stored plate spot (T = trained, A, B, contrastive C) and a sliding
   search over the frame. Trained spot or no match → frozen VLA.
2. **Scene gate.** VLM-L2 layout key vs all known spatial layouts; another scene type → no memory.
3. **Known layout** (key ≥ 0.76) → that layout's own self-distilled adapter (`tools/adapters/assets/kbdistil_*`) + lever toward
   its stored success point.
4. **New layout, known spot** → that spot's place memory (`pmB3`, `pmC1`, or the swap-2 adapter for spot A), attached after the
   lift, + 8-knob feedback lever toward the found plate (`tools/knobs`), stall breaker, descent near the goal.
5. **Counterfactual reach** (spot C only): the policy sees the matching trained layout for the first reach chunks (`cf_reach.py`).

## Files

| file | API | what |
|---|---|---|
| `placemem.py` | `plate_scores(F, keys)`, `plate_search(F, keys)`, `goal_xy(px)` | plate detection at stored pixels; sliding search; place point at table height |
| | `layout_key(ctx, obs)`, `best_cosine(k, keys)` | VLM-L2 agentview key; nearest known layout |
| `cf_reach.py` | `setup / program / on_step(ctx)` (env `CF_K`, `BY_INSTR`) | counterfactual-scene reach for the first K chunks |

## Run programs

| program | what | env |
|---|---|---|
| `run_place_bank.py` | the general swap entry (used by `library/auto.py`), flattened place_bank v1–v8 | `BANK_MODE`, `KNOWN`, `MIN_SCORE`, `SCENE_MIN`, `CF`, `PLACE_B`, ... (see file) |
| `run_compose.py` | paraphrase × swapped layout: `tools/language/run_canon` + `run_place_bank` | `COMPOSE_MODE` |

Old versions: `experiments/2026-10-31_s4_place-memory/programs/`.

## Assets

`assets/pmB3.{pt,json}`, `assets/pmC1.{pt,json}` (place memories for spots B and C), `assets/place_keys_v2.npy` (plate-spot keys,
incl. the contrastive spot C), `assets/bank_keys.pt` (known-layout keys), `assets/scene_keys.pt` (scene keys of the trained
spatial layouts). Also loads `tools/adapters/assets/kbdistil_*` (known layouts, spot A) and
`tools/perception/assets/references/reach_frames.npz` (cf_reach).

## Evidence (held-out 20-49)

- `run_place_bank` (v8): swap 0 11, 1 5, 2 26, 4 19, 5 15, 7 18, 8 16, 9 19 (/30) = **129/240** (frozen ~1/240); trained layouts
  not harmed. `run_compose` on spatial_swap 7: 13/30 (frozen 0/30).
- Gating matters: the swap-2 adapter on spatial_swap 8 attached from the start 1-2/10 dev, after the lift 22/30 held-out (E72).
- Plate keys right on 82/82 frames over 17 layouts; known layout ≥ 0.76 vs new ≤ 0.73; scene gate: goal scenes ≤ 0.61.
- Memories improve by self-distillation: pmB1 (3 successes) → pmB2 (13) → pmB3 (39); swap 9 16/30 → 19/30.

**Limits.** Spots the bank has no memory for fall back to `tools/perception/run_carry_handback.py` (via `auto.py`) or the frozen
VLA. A wrong pick (swap 1, 3, 6) is not fixed by placing; cf_reach helps only spot C.

Write-up: [`skills/place_memory.md`](../../skills/place_memory.md), [`skills/swap.md`](../../skills/swap.md).

## Sources

- LoRA (Hu et al., 2021): https://arxiv.org/abs/2106.09685 (added 2026-12-15).
- Retrieval of skill adapters by key, cf. LoRA routing / mixture of LoRA experts, e.g. LoraHub (Huang et al., 2023):
  https://arxiv.org/abs/2307.13269 (added 2026-12-15).
- Own findings: E72-E86, session 4: [`experiments/2026-10-31_s4_place-memory`](../../../experiments/2026-10-31_s4_place-memory/README.md).

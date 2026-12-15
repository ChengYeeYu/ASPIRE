# 2026-10-31_s4_place-memory

Focus: one task-free program for swapped layouts (place memories, place_bank8). Experiments E72-E89. Reconstructed on 2026-12-15 from the agent's `notes/SUMMARY.md` and
`notes/JOURNAL.md` (the full journal of this session is [JOURNAL.md](JOURNAL.md)). Code of this session (program versions in
`programs/candidates/`, lab scripts in `notes/lab/`) is archived: [GitHub at 64f8ff6](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/steer/library) and
`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`. Held-out rows: `library/INDEX.md`.


## Verified this session (held-out 20-49, 30 episodes; frozen 0-1/30 on every swap row)
| task | program | held-out | previous best |
|---|---|---|---|
| spatial_swap 8 (layout NO entry was trained on) | `xs8_pg.py`: swap-2 adapter switched on after the frozen VLA's lift (+ descend) | **22/30** | 0 |
| spatial_swap 8 | `place_bank.py` v1: task-free place-memory bank (plate spot + known layout, from the policy's own activations) | **23/30** | - |
| spatial_swap 8, paraphrase of spatial_lan 8 (pairing never seen) | `compose_lan_bank.py`: canon_v16 + place_bank2 | 12/30 | - |
| spatial_swap 8, GATING ABLATION | same memory attached from the start (`xs8_s2ad_desc.py`) | 4/30 (vs 22/30 gated) | - |
| spatial_swap 0 | `place_bank2.py`: + plate search + feedback lever (v1 without lever: 0/30) | **9/30** | 8/30 (hybrid) |
| spatial_swap 7 (spot B, ~26 cm beyond the capture radius) | `xb_pm2.py`: spot-B memory self-distilled from an internal stall-breaker teacher (teacher alone 1/30) | **19/30** | 18/30 (hybrid) |
| spatial_swap 9 (spot B) | `pb5_r3.py` (pmB3, 39 own successes) / `place_bank5` (pmB2) / `xb_pm2` | **19/30** / 16/30 / 9/30 | 17/30 (hybrid) |
| ONE general entry `place_bank5.py` (earlier auto.py path) | swap 0 8, 2 22, 4 11, 5 16, 7 18, 8 13, 9 16 (/30) | 104/210 | per-task programs |
| ONE general entry `place_bank8.py` (= auto.py's swap path now) | swap 0 **11**, 1 **5**, 2 **26**, 4 **19**, 5 15, 7 18, 8 16, 9 **19** (/30) | **129/240** (8 layouts; frozen ~1/240) | swap 0 9, 1 0, 2 28, 4 13, 5 18, 7 18, 8 23 (best per-task programs) |
| composition (paraphrase x layout never paired) | canon + bank: spatial_lan 8 x swap 8 12/30; spatial_lan 7 x swap 7 (spot B) 13/30 | | |
| ablations (held-out) | memory ungated 4/30 vs gated 22/30 (swap 8); no lever 0/30 vs lever 9-11/30 (swap 0); lever deadband 4/30 (swap 0), 9/30 (swap 8) | | |
| trained layouts (no harm) | place_bank: spatial 8 25/30 (frozen 16); place_bank5: spatial 4 19/30 (12), spatial 7 26/30 (25) | | |
auto.py v2: swap adapters chosen by RETRIEVAL (place_bank8), no task-id registry; fallback carry_handback4. Held-out curve (notes/curve.md): 27 tasks, frozen 120/810 -> library 551/810.

## Main findings (details: JOURNAL session 4, knowledge/place_memory.md, discoveries.md #38-50)
1. E72/E87: a self-distilled layout adapter is a PLACE MEMORY reusable on another layout with the same destination, if switched on
   after the lift; once holding it is read from image + state (an empty instruction keeps ~the full shift). E77: attached from
   the start it drops the bowl (it carries a layout-specific carry-height plan).
2. E73b/E75/E83/E86: task-free retrieval from the policy's own vision features: plate keys at stored pixels (82/82 frames), known
   layout key (0.76), scene gate (goal scenes <= 0.61 vs spatial >= 0.715), contrastive keys for memories learned from use.
3. E81/E81b/E88: beyond the capture radius the first (executed) steps of every plan pull back toward the memorised place point,
   anchored on PROPRIOCEPTION (proprio shift -0.3 -> -7.1 cm; image swap: no effect); an endpoint lever moves only the plan's end.
   Executed-motion knobs break the stall; as a teacher (1/30 alone) they yield students at 19/30 (swaps 7, 9). Proprio shifts
   also open the descent gate (closed loop 0/20): not usable as a lever.
4. E82/E84: on layouts where OTHER objects moved, the reach is biased by the scene image early and then committed through the
   state; showing the trained layout's frames for the first 6 chunks fixes the grasp (swap 1: 0/10 -> 10/10) but costs where the
   grasp was fine (swap 8) -> replayed only with the memory learned with it (spot C, swap 1 dev 4-6/20).
5. Feedback lever toward the found plate: helps where the memory overshoots (swap 0 0 -> 9/30), hurts where it lands (swap 8 23 ->
   13-16/30 with v5/v8); a 5 cm deadband does not fix it (place_bank9: swap 0 4/30, swap 8 9/30). Toward a KNOWN layout's stored
   success point (grasp offset included): swap 4 13 -> 19/30, swap 2 22 -> 26/30 held-out (place_bank8).
6. Negative: closed-form edits as place memories (E71 transfer 2/10; E85 imitation of executed motion 1/10); chained curriculum from
   unsuccessful carries (0/10); swaps 3, 6 (~40 cm, moved picks) and goal_swap 8 (moved bowl, marginal grasp; plate search works in
   goal scenes) stay ~0; goal_lan 3/5 untouched this session.

## Next steps
1. The found-plate lever on the place-memory path: needed on swap 0 (0 -> 8-11/30) but costs on swap 8 (22-23/30 without, 9-16
   with; not the release knob: place_bank10 10/30; not fixed by a 5 cm deadband: 9/30). Find a state-based rule for WHEN it should
   act; E89: the plate-centre goal is wrong for grasps that hold the bowl off-centre (swap 8 lands ~7 cm from it) -> estimate the
   bowl-in-hand offset (wrist view / grasp geometry) instead; then re-verify the single entry on all layouts.
2. Pick problems (swaps 3, 6, goal_swap 8): the counterfactual-scene reach fixes picks of objects that did NOT move; moved picks
   need a pick memory / reach retargeting found from the image (the session-3 reach knobs need a tracked offset).
3. Destinations > 30 cm (swap 6, swap 3): the stall breaker covers ~26 cm; try chaining memories (A then B-like) or executed-motion
   knobs with larger caps.
4. For the reserved-suite transfer: knowledge/recipes.md (session 4 section) is the recipe; memories/keys are scene-specific and must
   be grown on a new scene from a teacher's few successes.


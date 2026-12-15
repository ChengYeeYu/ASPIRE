# 2026-10-30_s3_knobs-and-adapters

Focus: 8 closed-form action knobs, internal controller, self-distillation, adapter banks. Experiments E42-E71. Reconstructed on 2026-12-15 from the agent's `notes/SUMMARY.md` and
`notes/JOURNAL.md` (the full journal of this session is [JOURNAL.md](JOURNAL.md)). Code of this session (program versions in
`programs/candidates/`, lab scripts in `notes/lab/`) is archived: [GitHub at 64f8ff6](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/steer/library) and
`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`. Held-out rows: `library/INDEX.md`.


## Verified this session (held-out 20-49; frozen 0/30 on every row)
| task | program | held-out | previous best |
|---|---|---|---|
| spatial_swap 2 | `kbdistil_swap2.py`: adapter self-distilled (25 s) from 6 successes of the internal knob controller, alone | **28/30** | 20/30 (carry_handback2) |
| spatial_swap 2 | `dest_swap_kb.py`: internal controller, 8-knob interface (VLA performs every action) | **18/30** | 9/30 (dest_swap_fb) |
| spatial_swap 2 | `kbdistil_swap2_one_k1a.py` / `_k1b.py`: adapter from ONE self-generated success (one-shot; both verified) | **16/30, 19/30** | - |
| spatial_swap 2 | `kbdistil_swap2_L11.py`: minimal adapter, ONE expert layer (L11 q/v, 18.6k of 323k params), same 6 successes | **17/30** | - |
| spatial_swap 2 / 5 | `closedform_swap{2,5}_descend.py`: TRAINING-FREE closed-form edit of one matrix (expert L11 v_proj, E71; fit from 6 / 3 teacher successes) + descend assist | **7/30 / 10/30** | swap 5: 8/30 (carry_handback2) |
| spatial_swap 5 | `kbdistil_r3_swap5.py`: ROUND 3, adapter from 20 self-generated successes (teacher + its own students), alone | **18/30** | 13/30 (round 2, 10 successes), 8/30 (carry_handback2) |
| spatial_swap 4 | `kbdistil_all_swap4_descend.py`: adapter (6 successes) + descend assist (z knob when stalled) | **10/30** | 11/30 (carry_handback2); round 3 (14 successes) also 10/30 |
| spatial_swap 2 / TRAINED spatial 2 | `swap_bank.py`: AdapterBank retrieved per episode from VLM-L2 image-token activations | **22/30** / 27/30 (frozen 23/30: no harm) | - |
| spatial_swap 5 + the spatial_lan 5 PARAPHRASE (unseen combination) | `compose_lan_swap.py`: canon_v16 rewrite + the swap-5 adapter (each alone 0/10 dev) | **10/30** | - |
auto.py: `adapters/registry.json` (verified adapters for spatial_swap 2 and 5). Panel v092 41/80 (v071 40, v056 40; gains are off-panel).
Held-out learning curve (tools/curve.py -> notes/curve.md): 25 verified tasks, frozen 119/750 -> library 509/750 (21 tasks above frozen).

## Main findings (details: JOURNAL, knowledge/action_expert.md (synthesis), network_map.md, discoveries.md #15-37)
1. E42/E49: the WHOLE ACTION is 8 near-independent closed-form knobs at action-expert L0 (endpoint x/y/z, rotations, gripper,
   speed; pinv of the mean feature Jacobian; gain 0.86-1.10 on unseen tasks, cross-talk < 0.1, transfers to goal scenes; also knobs
   on the executed 10 steps). E55: dense (~256 of 2048 neurons per knob). E58: the natural destination is NOT carried in the expert
   MLP stream (patching it reproduces 0%): it is re-read from the prefix by cross-attention; the knobs are a control input that
   overrides the plan. Library: steerlib/knobs.py.
2. Placing: LIBERO succeeds on CONTACT of the held object (E54: gripper closed at every success, frozen VLA included), so the
   'release bottleneck' is a DESCENT bottleneck. E60: in hovers the VLA plans no descent (-0.1 cm / 10 steps); a state at the
   memorised place point (virtual frame) or trained-layout images restore it (-4.0 / -3.5 cm) -> why hand-back hybrids work and
   the internal lever alone hovers. Gripper plan (still true): release is a global phase judgement (E43), counts down 10 steps per
   re-plan in distribution but freezes in swap hovers (E47), is a switch not a clock (E48); the gripper knob is a selective release
   lever (E44: 0.6 cm side effect vs 22-25 cm for neuron #1855).
3. Steering x adapter: E45 knobs and adapters add linearly; E50 self-distillation of the INTERNAL controller beats its teacher
   (dev 9/10 vs 4/10; held-out 28/30) because the teacher's actions are the VLA's own: same task and recipe, the hybrid's 9
   successes distil to 2/10 vs 9/10 from kb's 6 (E68; E57: frozen-VLA loss on the carries 0.58 vs 1.07); E52 the adapter re-memorises the place point for that instruction (not
   image reading); E51 sample efficiency 1-3 successes -> 1-3/10, 6 -> 9/10; E59 merging two adapters that encode the
   SAME correction by summing their deltas looked good offline (0.90 of the shift) but overshoots in closed loop (1/10); swap_bank.py: AdapterBank retrieved from VLM-L2 agentview-token
   activations picks the right adapter or none (trained layout, same instruction) 30/30 (E53, E56); without the gate the swap-2
   adapter takes the trained layout from 10/10 to 0/10 (dev), with it 27/30 held-out (frozen 23/30).
   Sample efficiency on swap 2 (unseen eps): ONE self-generated success -> 5/10 and 8/10, two -> 9/10 and 9/10, six -> 9/10.
   E62: the adapter's correction is spread over all expert layers, mostly in the value projections (v 0.66 vs q 0.28); but a
   restricted adapter on the single destination-reading layer L11 suffices for 7/10 dev, 17/30 held-out (E69).
4. Gating (paper target 2), HELD-OUT on spatial_swap 2 with the same tracking and lever: gated on holding + feedback 18/30 |
   gated + fixed dose 0/30 | always on + fixed dose 0/30 | always on + feedback 0/30: WHEN and HOW STRONGLY are both necessary. For an adapter
   the opposite: switching it on only after the grasp hurts (swap 4: 2/10 vs 6/10 always on, dev) - it encodes whole trajectories. Assists fired on stall
   (dev): swap 4 adapter alone 0/10, + release 2/10, + descend 4/10 (every success right after the assist fired).
5. Composition (target 3): language entry (canon) x layout entry (self-distilled adapter) on a paraphrase x swap combination never
   used in development: 7/10 dev, 10/30 held-out; each entry alone 0/10.
6. E61: the VLA descends to place only when its proprio state is within ~10 cm of the memorised place point (capture radius):
   swap shifts of 15-26 cm are outside it.
7. E63/E64/E66: WHERE the robot goes is set in the last ~3-5 of the 10 flow-matching steps by every route: the policy's own reading
   of the instruction (prefix-KV swap at the last 5 steps 94%, first 5 steps 6%), the knob (last 3 steps 83-96%) and the learned
   adapter (last 5 steps 81%); early flow steps are an instruction-independent prior that later steps wash out. In closed loop,
   the kb lever applied only at the last 3 flow steps keeps its effect: held-out 15/30 vs 18/30 (n.s.; dev 16/40 vs 11/40 was noise).
8. Iterated self-distillation (students' own successes): spatial_swap 5 held-out 13/30 (10 successes) -> 18/30 (20) -> 15/30
   (29: plateau); swap 4 10/30 -> 10/30. Bootstrapping on swap 2 from ONE teacher success: 5/10 -> 7/10 (dev unseen) after one round of own data.

## Negative / limits
- goal_swap: the reach knobs make the VLA grasp moved objects (21/25 grasps, swap_pp.py), but destination tracking fails: 0/25.
- goal_lan 3 by composition (open drawer, pose reset, the VLA's own carry retargeted into the self-located drawer, open_knob_place.py):
  the carry keeps the grasp and reaches the target (0.6 cm), but the rim-held bowl lands on the drawer front: 0/25.
- Controller variants (model-predictive on the 50-step endpoint, commit to a chunk, stall-feedback, executed-motion deadbeat,
  internal hand-back) did not beat kb; spatial_swap 0/7/9 remain limited by tracking precision (keep carry_handback4 there).
- spatial_swap 1 = bowl and plate exchanged (pick moved too): perception-free place exploration 0/20; exchange hypothesis with
  reach + velocity knobs 0/10 (no lift after off-memory grasps, drops).
- Stacking the swap adapter on the hybrid (ch4_adapter) = hybrid alone (5/10 each); relabelling hybrid carries with knob-steered VLA
  chunks (relabel_distill.py) 0/10; distilling the raw hybrid data works only weakly (swap 7 4/10, swap 2 2/10).

## Next steps
0. For the reserved-suite transfer: follow knowledge/recipes.md (swap): references -> internal teacher (dest_swap_kb) -> self-distil
   from the VLA's own successes (1 success already gives 16-19/30 on swap 2) -> registry.json; swap_bank for safe reuse.
1. Closed-form (training-free) edit of expert L11 v_proj (E71): min-norm Jacobian pseudo-inverse in weight space, 49 teacher obs:
   offline 0.78-0.98 of the lever shift on unseen eps; held-out 7/30 (swap 2) and 10/30 (swap 5, from 3 successes) with the descend
   assist (trained adapters 17-28/30). Next: constrain
   the fit on more states (whole trajectories, z/rotation), low-rank (rank 8) solution, or iterate the fit on the edited model.
2. Teachers for swap 0/7/9 whose actions are the VLA's own: kb4 (kb + virtual-frame hand-back) did not help (0/5 on 7/9); beyond
   ~20 cm the internal levers lose the grasp/lift (swap_vel on swap 1). Saved obs during a virtual frame hold the virtual state.
3. A 'where' signal better than feature tracking: the wrist view at the hover (E29/E60) for the last few cm.
4. PANEL2 (tools/panel.py panel2: spatial_swap 4/5/9) exists; 5 dev eps per task did not separate versions (v056 = v080 = 8/15):
   the learning curve for swap tasks needs held-out numbers or more episodes per task.


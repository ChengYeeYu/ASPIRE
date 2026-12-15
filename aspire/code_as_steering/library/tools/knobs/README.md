# tools/knobs: closed-form action knobs inside the action expert

**Problem it solves.** Move what the frozen VLA does (where it reaches, where it places, when it opens the gripper) while the
VLA still produces every action. The action expert's first layer carries a linear, shared code of the planned motion (E40, E42):
the pseudo-inverse of the mean endpoint Jacobian gives a "knob" for each feature, with no training.

## Files

| file | API | what |
|---|---|---|
| `knobs.py` | `load(phase, layer, kind)`, `vector(K, x=, y=, z=, rx=, ry=, rz=, grip=, speed=)` | stored knobs; the vector that changes the wanted features and holds the others |
| | `install(ctx, layer, get_vec)` | hook: add a per-chunk vector at an expert layer's MLP output (all action tokens, all flow steps) |
| | `predict(ctx, obs)`, `features(chunk)` | the VLA's own chunk inside a program (model-predictive doses); chunk features |
| | `build(lab, items, layer, feats)` | new knobs from any observations in seconds (Jacobian per observation, pinv of the mean) |
| `levers.py` | `sparse_neurons(lab, examples, where, layers, l1, steps)`, `apply`, `install` | lever discovery by minimal sufficient intervention: proximal-L1 search over MLP neurons |

Assets (`assets/`): `knobs_{reach,transport,prerelease}_L{0,4,8}.pt` (E42), `early_{reach,transport}_L0.pt` (E49, knobs on the
executed first 10 steps), `dest_pinv_L0.pt` (E40/E41 destination interface),
`dest_expert0_y8.pt` (E37 gradient-learned vector), `dest_iface_L0.pt` (E39). Removed 2026-12-15 as unused: `dest_pinv_L4/L8`, `reach_pinv_L0`, `clock_L0`.

## Evidence

- Offline: gain 0.86-1.10 per feature on unseen tasks, cross-talk < 0.1; also in goal scenes (0.85-1.15).
- Gripper knob `vector(K, grip=-1.5)` = selective release lever: 0.6 cm side effect (single neuron #1855: 22-25 cm).
- Closed loop, held-out: internal controller `tools/knobs/run_controller.py` (was dest_swap_kb) (tracked offset → x/y knobs while holding, integral
  feedback, gripper-knob release) spatial_swap 2 0 → 18/30. Gating ablations: always-on or fixed-dose 0/30 each.
- Knobs act in the last 3-5 of the 10 flow-matching steps (E63): lever only at the last 3 steps keeps 15/30.

**Limits.** Knobs are dense (~256 of 2048 neurons each, E55). Beyond ~15-20 cm from the memorised place point the VLA stops
descending (proprio anchor, E61, E121): knobs move the plan's end point, not the first executed steps. Use `early_*` knobs
(executed motion) as a stall breaker.

Used by: `run_controller.py`, `tools/place_memory/run_place_bank.py`; teacher for self-distillation (`tools/adapters`).
Write-up: [`skills/action_expert.md`](../../skills/action_expert.md).

## Run programs

| program | what | env |
|---|---|---|
| `run_controller.py` | internal controller: tracked plate offset → 8 knobs at expert L0 while holding, integral feedback, release knob (was `dest_swap_kb`) | `GAIN`, `FB`, `IFACE`, `REL_*` |

## Assets

`assets/*.pt`: knob directions and interfaces (`knobs_transport_L0`, `early_transport_L0`, `dest_expert0_*`, ...). Loaded by name:
`knobs.load(phase, layer, kind)` → `<kind>_<phase>_L<layer>.pt`; `run_controller.py` env `IFACE` / `VX` / `VY`.

## Sources

- Own discovery (no prior method): E37 → E40 → E42 → E49, sessions 2-3:
  [`experiments/2026-10-27_s2_internal-destination`](../../../experiments/2026-10-27_s2_internal-destination/README.md),
  [`experiments/2026-10-30_s3_knobs-and-adapters`](../../../experiments/2026-10-30_s3_knobs-and-adapters/README.md).
- Related activation steering (from `skills/literature.md`): ActAdd https://arxiv.org/abs/2308.10248, CAA
  https://arxiv.org/abs/2312.06681, DiMaS (steering SmolVLA's action expert) https://arxiv.org/abs/2607.14280, mechanistic FFN
  steering of VLAs (Häon et al.) https://arxiv.org/abs/2509.00328.

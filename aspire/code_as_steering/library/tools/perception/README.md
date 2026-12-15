# tools/perception: where things are, from the policy's own vision features

**Problem it solves.** Programs may not read simulator state, so they must find moved objects, the plate, and which known layout
they are in from the camera image. The policy's own SigLIP patch features and VLM activations are enough.

## Files

| file | API | what |
|---|---|---|
| `scene.py` | `patch_features(vla, img)` | the policy's SigLIP patch features (32×32×768), raw image orientation |
| | `region(F, px, tau, radius)`, `track(F_ref, mask, F_live)` | grow an object region by feature similarity; template matching for its displacement |
| | `project(X)`, `backproject(px, z)` | fixed agentview camera model (`assets/agentview_H.npy`) |
| | `table`, `footprint`, `blobs`, `find_moved`, `locate`, `disc_mask`, `patch_mask` | colour / footprint utilities |
| `placemem.py` | `plate_scores(F, keys)`, `plate_search(F, keys)`, `goal_xy(px)` | plate detection at stored pixels; sliding search; place point at table height |
| | `layout_key(ctx, obs)`, `best_cosine(k, keys)` | VLM-L2 agentview key; nearest known layout |

## Evidence

- `scene.track`: plate displacement error 2 cm on spatial_swap 0; 1-5 cm on 2/3 of spatial_swap 1; fails for very large moves.
- `placemem.plate_scores`: right on 82/82 frames over 17 layouts. Layout key: known ≥ 0.76 vs new ≤ 0.73; scene gate: goal
  scenes ≤ 0.61 vs spatial ≥ 0.715.
- Reading the plate position inside the network is limited to ~8-11 cm (E119, E120, E126), so perception stays in program code.

**Caveat (open).** `project` / `backproject` use a fixed camera calibration constant. The operator accepted it provisionally; it
is still a review item.

Used by: `tools/retrieval/run_place_bank.py`, `tools/knobs/run_controller.py`, `run_carry_handback.py`, `cf_reach.py`. Write-ups: [`skills/swap.md`](../../skills/swap.md),
[`skills/place_memory.md`](../../skills/place_memory.md).

## Run programs

| program | what |
|---|---|
| `run_carry_handback.py` | program-carry hybrid: the program carries the object to the tracked goal, then hands back to the VLA (was `carry_handback4`) |
| `cf_reach.py` (module) | counterfactual-scene reach: show the matching trained layout for the first reach chunks (used by `run_place_bank.py`) |

## Assets

`assets/agentview_H.npy` (camera homography), `assets/references/<suite>__<task>.npz` (reference frames, `make_reference.py`),
`assets/references/reach_frames.npz` (`record_reach_frames.sh`), `assets/place_keys*.npy` (plate-spot keys),
`assets/bank_keys.pt` (known-layout keys), `assets/scene_keys.pt` (scene keys of the trained spatial layouts).

## Sources

- SmolVLA, the policy whose features are used (Shukor et al., 2025): https://arxiv.org/abs/2506.01844 (added 2026-12-15).
- Own findings: E08 (SigLIP features localise a moved object), E14, E34 (reference voting), E73b-E86 (plate keys, layout keys,
  scene gate), sessions 1 and 4.

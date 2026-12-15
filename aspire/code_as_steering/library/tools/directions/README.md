# tools/directions: steering vectors (mean-difference directions)

The seed method of the project, before any agent work: record per-layer activations, take the difference of means between two
groups of episodes, and add it (scaled by the spread along it) to an MLP output during the whole episode.

| file | API / CLI | what |
|---|---|---|
| `directions.py` | `episode_means`, `contrast(pos, neg)`, `success_direction(data, where)`, `shift_direction(target, source, where)` | unit vector per layer + spread |
| `record.py` | `python library/tools/directions/record.py --suite S --task T --episodes 0-39` | roll out and record mean MLP outputs per layer → `outputs/record/` |
| `make_direction.py` | CLI `--name --record --kind success\|shift:<suite> --where vlm\|expert` | store a direction in `assets/<name>.pt` (`harness.library.save_direction`) |
| `sweep.py` | CLI `--direction --where --layers --strengths --episodes` | fixed layer × strength sweep → `outputs/sweep/` |
| `pilot.py` | CLI `--trained S --perturbed S_lan` | record → direction → sweep, end to end |

A program uses a stored direction with `ctx.push(name, layer, sigmas)` (`harness/library.py`); `run_program.py --direction`
applies one without a program.

## Evidence

Weak. Probe directions are read-outs, not levers: pushing ±4 sd moves the reach ≤ 2 cm (E12, `skills/network_map.md`); the
methods in the other folders replaced this one. Kept because the seed comparison (`scripts/agent/compare_library.py`) and early
sessions use it. `assets/` is empty: the directions of the first sessions are in the archive (`library/README.md`, History).

## Sources

- Activation addition (Turner et al., 2023): https://arxiv.org/abs/2308.10248 (added 2026-12-15).
- Contrastive activation addition (Rimsky et al., 2024): https://arxiv.org/abs/2312.06681 (added 2026-12-15).

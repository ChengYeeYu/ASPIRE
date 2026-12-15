# tools/analysis: offline-lab helpers and small interventions

Tools to find out where something lives in the network before writing an intervention. Most experiments run in the offline lab
(`steer/lab.py`: one forward pass on a saved observation in ~0.5 s, fixed noise) and are then confirmed in the simulator.

| file | API | what |
|---|---|---|
| `analysis.py` | `load()`, `tokens(instr)`, `spans(instr)`, `path(chunk)`, `summary`, `dist` | (policy, Lab, Neurons) on the GPU; prefix token slices (177 tokens: image 0:64, wrist 64:128, lang 128:128+n, state 176); chunk displacement (0.0095 m per action unit per step) |
| `bank.py` | `build(lab, files, layers, where, extra_labels)` | activation banks over saved episodes with real-token language segments and custom labels (for probes, `steer/interp.py`) |
| `attention.py` | `patch(m, bias_fn, record)`, `patch_ctx(ctx, bias_fn)`, `segment_bias(...)` | add a logit bias per (layer, query range, key range); record attention |
| `gates.py` | `gripper_closed(obs)`, `phase(obs, memory)`, `attention_share(...)` | conditions for WHEN to intervene |
| `interventions.py` | `push(ctx, direction, layer, sigmas)`, `ablate`, `scale_output` | additive steering, ablation, rescaling through `ctx` (undone after the episode) |
| `frames.py` | CLI `frames.py out.png ep.npz ...` | grid of agentview frames of saved episodes |
| `bg.sh` | `bg.sh <lab script> <log> [args]` | start an offline lab job in the background |

Lessons (negative, keep in mind): attention-logit boosts toward images do not retarget a reach (E06); noun-token attention does
not localise objects (E07); linear-probe directions are read-outs, not levers (E12: ≤ 2 cm); offline proxies misled twice in
closed loop, so always confirm in the simulator. When the intervention acts matters as much as what it does (gated 18/30 vs
always-on 0/30).

## Sources

- Activation patching / causal tracing: ROME (Meng et al., 2022): https://arxiv.org/abs/2202.05262 (added 2026-12-15).
- Attribution patching (Nanda, 2023): https://www.neelnanda.io/mechanistic-interpretability/attribution-patching (added 2026-12-15).
- Linear probes (Alain & Bengio, 2016): https://arxiv.org/abs/1610.01644 (added 2026-12-15).
- Attention steering, PASTA: https://arxiv.org/abs/2311.02262; directional ablation (Arditi et al.):
  https://arxiv.org/abs/2406.11717; ITI: https://arxiv.org/abs/2306.03341 (from `skills/literature.md`).

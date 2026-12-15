# Code-as-Steering

A coding agent builds a library of programs that steer a **frozen** vision-language-action model (SmolVLA) at inference time,
using what it learns in simulation (LIBERO / LIBERO-PRO). The VLA weights never change; all adaptation lives in the library.
The design document is `doc/code_as_steering.pdf` (source `doc/code_as_steering.tex`).

This branch holds only this folder. The Python environment is a copy of `aspire/sim/.venv-libero` (LIBERO-PRO, robosuite) from a
checkout of another branch (`setup_env.sh`, `SIM_VENV=...`).

## Question

Can a coding agent dissect a frozen VLA, discover interventions that make it solve tasks it fails (activation steering, neuron
pushes, attention edits, instruction rewrites, action edits, small adapters, and combinations of them), verify them, keep them as
reusable code, and reuse them on new tasks, getting close to what one-shot fine-tuning would give?

## How it works

1. **Frozen policy in the loop.** `lerobot/smolvla_libero` (450M; a 16-layer VLM prefix encoder, width 960, and a 16-layer
   flow-matching action expert, width 720, that denoises 50-action chunks in 10 steps). Rollouts copy lerobot's LIBERO evaluation.
2. **Open programs.** A program may define `setup(ctx)`, `program(t, obs, internals, ctx)` (steering terms before each action
   chunk), `on_step(t, obs, action, ctx)` (replace actions) and `on_end(result, ctx)`. `ctx` exposes the whole model, hooks and
   patches (undone after the episode), the instruction, per-episode memory and free logging. Two hard rules: no simulator ground
   truth, and frozen weights identical after every episode (checked).
3. **Introspection.** Per chunk: attention shares of the action tokens on agentview / wrist / instruction / state / action tokens,
   MLP norms, projections on named directions, plus anything the program logs.
4. **Fast experiments.** The offline lab predicts action chunks on saved observations in about 0.5 s (fixed noise, so differences
   are causal), captures and swaps activations, attributes action features to single MLP neurons and pushes neurons with the dose
   recipe used for LLM neuron steering; LoRA adapters train in seconds and detach exactly.
5. **Library.** `library/steerlib/` is real Python (interventions, gates, analysis, instruction tools), indexed with evidence;
   directions, adapters, programs, notes and the agent's lab notebook live beside it.
6. **Agent and verification.** The research agent (`prompts/explorer.md`) works unattended for hours: diagnoses, runs causal
   experiments, writes programs, screens them on 5-10 development episodes (initial states 0-19) and requests verification.
   The driver verifies on held-out initial states 20-49 against the frozen VLA (one-sided Fisher test) and records the result in
   `library/INDEX.md`. A shorter ASPIRE-style round (`prompts/agent.md`: 3 candidates, repairs from traces, library update) also exists.

## Status (2026-11-01, after four 8 h agent sessions, library v147)

Held-out: initial states 20-49, 30 episodes per task, Fisher test; see `library/INDEX.md`. The agent's own summary is in
`library/notes/SUMMARY.md` (session-4 block first), how the action expert works is in `library/knowledge/action_expert.md`,
and the logbook of every run is `reports/activity/latest.html`.

Session 4: **one general program for swapped layouts, no task id** (`place_bank8.py`). It reads the plate's location
from the policy's own vision features, then picks a known layout's adapter, or a phase-gated "place memory" adapter plus a
knob controller toward the found plate.
- Held-out, frozen 1/240 -> **129/240** over `spatial_swap` 0, 1, 2, 4, 5, 7, 8, 9 (11, 5, 26, 19, 15, 18, 16, 19 of 30). The
  best separate per-task programs together also reach 129/240.
- First successes on `spatial_swap` 1 (5/30), where bowl and plate exchange places. The reach is fixed by showing the trained
  layout's frames for the first 6 chunks.
- A layout adapter reused on a layout it never saw: the swap-2 adapter on `spatial_swap` 8 gives 22/30 when switched on after
  the lift, and 4/30 when on from the start.
- Far plate spot (`spatial_swap` 7 and 9, beyond the ~20 cm reach of every lever): a weak internal teacher (1/30) seeds
  self-distillation over 13 -> 39 own successes, reaching 19/30 on both.
- Composition with no task id: language rewrite + the general bank on paraphrase x swap pairings never seen: `spatial_swap` 8
  12/30, 7 13/30.
- Mechanisms: a foreign adapter drops the bowl because it carries its layout's carry height. Levers stall far from memory
  because each plan's executed first 10 steps pull back toward the memorised spot while the endpoint moves. Once holding, the
  place memory barely depends on the instruction.
- **Correction (verification confound, fixed):** until now `scripts/verify.py` ran the frozen arm with 50-step replanning while
  most programs replan every 10. On the swapped layouts this changes nothing, since frozen is 0-1/30 either way. On trained
  layouts the frozen policy with 10-step replanning scores 29, 18, 25, 25 of 30 on `libero_spatial` 2, 4, 7, 8. So the
  retrieval banks do no harm there and give no gain (27, 19, 26, 25), and the promotion of `place_bank` on `libero_spatial` 8
  (25 vs 16) was the replanning, not the program. The frozen arm now replans as often as the program.
- Caveats: the plate search uses the fixed agentview camera model to turn a pixel into a place point (the calibration ruling
  is still pending). Later versions (`place_bank9`, `place_bank10`) did not beat v8.

Sessions 2-3 (swapped layouts, mostly internal; frozen 0/30 on every swap task):
- **Internal destination controller** (closed-form Jacobian interface at expert layer 0, gated on holding, feedback dose):
  spatial_swap 2 0 -> 18/30. Ablations (held-out): always-on 0/30, always-on + feedback 0/30, fixed dose 0/30; pushing only in
  the last denoising steps keeps 15/30 (the destination is decided in the last 3-5 of 10 steps).
- **Self-distillation:** LoRA adapters trained on the controller's own successes, run alone: spatial_swap 2 28/30 (6 successes),
  16/30 and 19/30 from **one** success each, 17/30 with one expert layer (L11, 18.6k params); spatial_swap 5 13 -> 18/30 after
  pooling the students' own successes (round 3; round 4 15/30); spatial_swap 4 10/30 (with a descend assist; no gain from rounds).
- **Retrieval-gated reuse:** an AdapterBank keyed on first-frame VLM activations picks the adapter: swap 2 22/30, and the trained
  layout keeps working (27/30 vs frozen 29/30 at the same 10-step replanning; the ungated adapter breaks it, 0/10 dev).
- **Composition on an unseen pairing:** language rewrite rule + layout adapter on (paraphrase x swapped layout): spatial_swap 5
  10/30, each alone 0/10 dev.
- **Training-free closed-form weight edit** of expert L11 (from 49 controller observations) + descend assist: swap 2 7/30,
  swap 5 10/30.
- Mechanisms: 8 closed-form action knobs at expert L0 (x, y, z, rotations, grip, speed); release is a global phase judgement;
  hovering comes from receding-horizon procrastination; the swap bottleneck is the descent, gated by distance to the memorised
  place point (~10 cm capture radius); internal levers work within ~15-20 cm of memorised behaviour, not beyond (swap 1/3/6/8 at 0).
- Negative: merged two-adapter composite (1/10, corrections summed), multi-task adapter, offline proxies that misled twice.
- Caveat: the composition program picks its adapter by task id (the retrieval bank removes that need elsewhere).

Session 1 (2026-10-26, 21 tasks promoted):
- **Paraphrased instructions, 15 tasks:** `goal_lan` 0, 6, 7, 8, 9 and `spatial_lan` 1-9 (e.g. goal_lan 7: 1/30 -> 29/30;
  spatial_lan 1-9 mostly 0/30 -> 19-27/30).
- **Swapped positions, 6 tasks** (frozen 0/30 everywhere): `spatial_swap` 0, 2, 4, 5, 7, 9 (8-20/30). `goal_swap` still unsolved.
- **In-network steering, text unchanged:** a closed-form rank-one edit of VLM layer 1 teaches "switch" = "turn", fitted live on one
  observation (goal_lan 7: 1 -> 29/30; goal_lan 9: 15 -> 26/30); a "place" = "put" fact learned on one sentence transfers to others
  (goal_lan 8: 0 -> 25/30).
- **Mechanisms** (`library/knowledge/network_map.md`): paraphrase failures are lexical (unknown verbs look like object nouns); the
  action expert reads the instruction as (token, position) pairs through its cross-attention layers, the verb only in its own
  token; targets are memorised per instruction (images steer how, not where); destinations interpolate smoothly along the
  destination noun's representation; one action-expert neuron (layer 4, #1855) controls gripper timing.
- **Learning:** one self-generated success trains an adapter that teaches a paraphrase (0/10 -> 3/5), but adapters did not transfer
  across tasks and 7 hybrid successes were not enough for a swapped layout.
- Caveats: the swap wins are hybrids (the program carries the object to the image-tracked destination and hands back to the VLA);
  some rewrites coincide with the target's trained wording through other sentences; the agentview camera model is used as a
  calibration constant (pending review).

Next: library-transfer comparison on the unseen `libero_10_lan` (seed vs grown library, same agent and budget, reserved suites
still untouched), then an equal-budget LoRA baseline for sample efficiency.

## Layout

| path | what |
|---|---|
| `setup_env.sh` | creates `.venv`: a copy of `../sim/.venv-libero` (torch cu128, LIBERO-PRO, robosuite) plus `lerobot[smolvla]` and `peft` |
| `steer/rollout.py` | episode loop identical to lerobot's LIBERO eval; programs, introspection, traces and saved observations plug in here |
| `steer/hooks.py` | additive steering on MLP outputs (VLM and action-expert layers) and activation recording |
| `steer/introspect.py` | per-chunk internals: attention shares per segment, MLP norms, projections |
| `steer/directions.py`, `steer/library.py` | contrast directions; the program API (`Context`), direction files, program loading, weight check |
| `steer/lab.py` | offline lab: chunk prediction, capture, edit and swap activations; `Neurons`: attribution patching, dosed pushes |
| `steer/interp.py` | classic interpretability: activation bank over saved episodes, neuron selectivity (AUROC / correlation), max-activating examples, linear probes (grouped by episode), word-selective neurons |
| `steer/lora.py` | LoRA adapters: attach, train on saved episodes, save, load, detach |
| `scripts/baseline.py` | frozen success rate per task |
| `scripts/record.py`, `make_direction.py`, `sweep.py`, `pilot.py` | record activations, build directions, fixed layer x strength sweeps |
| `scripts/run_program.py` | evaluate a program (or `none`) on development episodes; `--trace`, `--save-obs` |
| `scripts/verify.py` | held-out verification (episodes 20-49), Fisher test, promotion into the library |
| `scripts/explore.py` | runs the research agent unattended and verifies what it submits |
| `scripts/agent_round.py` | one ASPIRE-style round on one task |
| `scripts/tables.py` | LaTeX tables for the design document (baseline, sweeps, verified results) |
| `scripts/compare_library.py` | library-transfer comparison: seed vs grown library on unseen tasks, isolated arm copies |
| `prompts/explorer.md`, `prompts/agent.md` | agent instructions |
| `library/` | `steerlib/` (code + README index), `directions/`, `adapters/`, `programs/`, `tools/`, `notes/` (JOURNAL.md), `INDEX.md`, `LITERATURE.md`, `LITERATURE_REVIEW.md` |
| `doc/` | design document |
| `reports/activity/` | activity logbook: `activity_<library version>.html` (one per version) and `latest.html`, built by `scripts/activity.py` |
| `outputs/` | results (gitignored) |

## Quick start

```bash
./setup_env.sh
.venv/bin/python scripts/baseline.py --suites libero_goal libero_goal_lan --episodes 10
.venv/bin/python scripts/run_program.py --program none --suite libero_goal_lan --task 7 --episodes 0-9 --trace --save-obs
.venv/bin/python scripts/explore.py --hours 8          # research agent + verification
.venv/bin/python scripts/tables.py && (cd doc && ~/miniconda3/envs/tex/bin/tectonic code_as_steering.tex)
```

Safety: generated code runs with full Python access (see the top-level `CLAUDE.md`).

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
and the logbook of every run is `experiments/activity/latest.html`.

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
- **Correction (verification confound, fixed):** until now `scripts/pipeline/verify.py` ran the frozen arm with 50-step replanning while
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

```
harness/            core package: imported by everything, changed rarely
scripts/pipeline/   command-line tools of the evaluation pipeline (run, verify, baseline, adapt, panel, curve, demos, split, tables)
scripts/agent/      drivers of the research agent (explore, agent_round, compare_library, activity)
library/            what the agent builds: skills/ (what works), tools/<method>/ (code, run_* programs, assets/)
experiments/        one folder per session/run (what went wrong, versions, findings) + activity/ (agent timelines)
prompts/            agent instructions
tc1/                SLURM scripts for the NTU TC1 cluster
doc/                design document
outputs/            results (gitignored)
```

**Core (`harness/`)**

| file | what |
|---|---|
| `rollout.py` | episode loop identical to lerobot's LIBERO eval; programs, introspection, traces and saved observations plug in here; `parse_episodes` |
| `library.py` | the program API (`Context`), program loading, direction files, weight check |
| `hooks.py` | additive steering on MLP outputs (VLM and action-expert layers) and activation recording |
| `introspect.py` | per-chunk internals: attention shares per segment, MLP norms, projections |
| `lab.py` | offline lab: chunk prediction, capture, edit and swap activations; `Neurons`: attribution patching, dosed pushes |
| `lora.py` | LoRA adapters: attach, train on saved episodes, save, load, detach; `AdapterBank` |
| `versions.py` | content-addressed library snapshots under `outputs/library_versions/` |

**Pipeline (`scripts/pipeline/`)**

| file | what |
|---|---|
| `run_program.py` | evaluate a program (or `none`) on development episodes; `--trace`, `--save-obs` |
| `verify.py` | held-out verification (episodes 20-49), Fisher test, row in `library/INDEX.md` |
| `baseline.py` | frozen success rate per task |
| `adapt.py` | meta-learning harness: an adaptation entry (`library/adapt.py`, ...) on new tasks with a fixed budget |
| `demos.py`, `meta_split.py` | LIBERO-90 demonstrations; fixed meta-train / meta-test split |
| `baselines/` | self-imitation LoRA baseline (no steering) |
| `panel.py` | is the library getting better? each library version's `auto.py` on a fixed 16-task dev panel → `experiments/panel.md` |
| `curve.py` | held-out learning curve per library version from `library/INDEX.md` → `experiments/curve.md` |
| `tables.py` | LaTeX tables for the design document |

**Agent (`scripts/agent/`)**

| file | what |
|---|---|
| `explore.py` | runs the research agent unattended and verifies what it submits |
| `agent_round.py` | one ASPIRE-style round on one task |
| `compare_library.py` | library-transfer comparison: seed vs grown library on unseen tasks, isolated arm copies |
| `activity.py` | timeline of what the agent did → `experiments/activity/` |

Method code that used to live in the core package and `scripts/` is now in the library: steering directions (`record`, `make_direction`,
`sweep`, `pilot`, `directions`) in `library/tools/directions/`, `interp.py` in `library/tools/analysis/`, the rank-one edit
`edit.py` in `library/tools/language/`.

## Quick start

```bash
./setup_env.sh
.venv/bin/python scripts/pipeline/baseline.py --suites libero_goal libero_goal_lan --episodes 10
.venv/bin/python scripts/pipeline/run_program.py --program none --suite libero_goal_lan --task 7 --episodes 0-9 --trace --save-obs
.venv/bin/python scripts/agent/explore.py --hours 8          # research agent + verification
.venv/bin/python scripts/pipeline/tables.py && (cd doc && ~/miniconda3/envs/tex/bin/tectonic code_as_steering.tex)
```

Safety: generated code runs with full Python access (see the top-level `CLAUDE.md`).

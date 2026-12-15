# Steering library

The library holds only what is **current and reusable**. The history of every run lives in `../experiments/`.

```
library/
├── skills/            what works, when to use it, evidence (Markdown). Start with skills/README.md.
├── tools/<method>/    one folder per method:
│     README.md          API, evidence, sources (paper links)
│     *.py               reusable modules (import them)
│     run_*.py           ready-to-run programs (scripts/pipeline/run_program.py --program library/tools/<method>/run_x.py)
│     assets/            the weights and data this method loads (adapters, keys, edits, reference frames, ...)
├── tools/templates/   program templates that adapt.py and the compilers fill in (plus example_program.py)
├── tools/helpers/     small shared helpers: gates, interventions, frame grids, trace summaries, probe programs
├── auto.py            entry point for a perturbed task: dispatches by suite to the run_* programs
├── adapt.py           the adaptation procedure for new tasks (scripts/pipeline/adapt.py --entry library/adapt.py)
└── INDEX.md           held-out verification results (written by scripts/pipeline/verify.py)
```

Each run program is ONE file (the latest version). Older versions of it are in the experiment folder that made them
(`../experiments/<session>/programs/`), with the results that led to the next version.

## Methods (tools/)

| package | method | best held-out result |
|---|---|---|
| [`tools/language`](tools/language/README.md) | instruction rewrite into the training dialect; in-network word edits | goal_lan 7: 1 → 29/30 (text unchanged) |
| [`tools/knobs`](tools/knobs/README.md) | closed-form action knobs at action-expert L0; lever discovery | internal controller spatial_swap 2: 0 → 18/30 |
| [`tools/perception`](tools/perception/README.md) | object tracking and scene keys from the policy's own vision features | used by every swap program |
| [`tools/place_memory`](tools/place_memory/README.md) | swapped layouts: find the plate spot from the policy's own features, attach that spot's place-memory adapter after the lift, feedback lever | 129/240 held-out over 8 layouts (frozen ~1/240) |
| [`tools/adapters`](tools/adapters/README.md) | self-distillation into LoRA adapters; routing by the VLA's own key | spatial_swap 2: 28/30 from 6 own successes; routed LoRA 33/60, no damage |
| [`tools/retrieval`](tools/retrieval/README.md) | retrieval of trained skills that contain a new goal; skill-plan programs | 82/130 vs 17/130 on new tasks (text-level) |
| [`tools/weight_programs`](tools/weight_programs/README.md) | programmed weight edits: associations, appended units, task paths | task path 15/60 with old tasks protected |
| [`tools/directions`](tools/directions/README.md) | steering vectors from mean activation differences (seed method) | weak: ≤ 2 cm reach shift |
| [`tools/analysis`](tools/analysis/README.md) | offline-lab tools: activation banks, attention edits | discovery tools |
| [`tools/helpers`](tools/helpers/README.md) | gates, interventions, frame grids, trace summaries, probe programs | shared by the above |
| [`tools/templates`](tools/templates/README.md) | templates for generated programs | used by `adapt.py` and the compilers |
| [`tools/evaluation`](tools/evaluation/README.md) | development panel, held-out learning curve | |

## Run programs

| program | use |
|---|---|
| `auto.py` | dispatcher: `*_lan` → `run_canon`, `*_swap` → `run_place_bank` (fallback `run_carry_handback`), else the frozen VLA |
| `tools/language/run_canon.py` | rewrite a paraphrase into the training dialect (flattened canon v12–v16) |
| `tools/language/run_lexedit.py`, `run_lexfacts.py` | in-network language fixes (text unchanged) |
| `tools/place_memory/run_place_bank.py` | one task-free program for swapped spatial layouts (flattened place_bank v1–v8; 129/240 held-out over 8 layouts) |
| `tools/place_memory/run_compose.py` | paraphrase × swapped layout: `run_canon` + `run_place_bank` (`COMPOSE_MODE`) |
| `tools/perception/run_carry_handback.py` | program-carry hybrid for scenes the bank does not know |
| `tools/knobs/run_controller.py` | internal knob controller (teacher for self-distillation) |
| `tools/adapters/run_adapter.py` | attach a stored adapter (`STEER_ADAPTER=<name>`, e.g. `kbdistil_swap2_expert` with 10-step replanning) |

Alternative adaptation entries: `tools/adapters/adapt_routed.py`, `tools/weight_programs/adapt_taskpath.py`,
`tools/weight_programs/adapt_assoc.py` (`scripts/pipeline/adapt.py --entry <file>`).

## Rules for a run (agent)

1. Work in `../experiments/<YYYY-MM-DD>_<topic>/<suite>__<task>/` (copy `../experiments/_template/`). Program versions
   (`*_v1.py`, `*_v2.py`, ...), lab scripts, trial weights and the run's README go there.
2. Only the latest, general version goes into `tools/<method>/`, as one file (`run_<name>.py` for a program, a module otherwise),
   with no imports of older versions: arguments or env knobs instead of copies, no task ids, a README row with evidence and the
   source (paper link, or the experiment that found it). Weights it loads go into `tools/<method>/assets/`.
3. What worked, and when to use it, goes into `skills/` (update the matching file; link the experiment).
4. Imports: `from tools.<method> import <module>`. The `library/` folder is on `sys.path` for every program.

## History

The library before the 2026-12-15 restructure (all versions, dead ends, 300 MB of weights) is archived outside the repository
(`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`) and on GitHub at commit
[`64f8ff6`](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/code_as_steering/library).

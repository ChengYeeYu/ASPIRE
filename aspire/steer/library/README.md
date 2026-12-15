# Steering library

The library holds only what is **current and reusable**. The history of every run lives in `../experiments/`.

```
library/
├── skills/          what works, when to use it, evidence (Markdown). Start with skills/README.md.
├── tools/<method>/  reusable code, one package per method: README.md (API, evidence, sources/papers) + code + assets/
├── programs/        entry programs (thin: they import tools) + templates/ for generated programs
├── weights/         weights that promoted programs load (adapters/, edits/)
├── data/            data used by tools and programs (reference frames, skill index, experience store)
├── adapt.py         the adaptation procedure for new tasks (scripts/adapt.py --entry library/adapt.py)
└── INDEX.md         held-out verification results (written by scripts/verify.py)
```

## Methods (tools/)

| package | method | best held-out result |
|---|---|---|
| [`tools/language`](tools/language/README.md) | instruction rewrite into the training dialect; in-network word edits | goal_lan 7: 1 → 29/30 (text unchanged) |
| [`tools/knobs`](tools/knobs/README.md) | closed-form action knobs at action-expert L0; lever discovery | internal controller spatial_swap 2: 0 → 18/30 |
| [`tools/perception`](tools/perception/README.md) | object tracking and scene keys from the policy's own vision features | used by every swap program |
| [`tools/adapters`](tools/adapters/README.md) | self-distillation into LoRA adapters; routing by the VLA's own key | spatial_swap 2: 28/30 from 6 own successes; routed LoRA 33/60, no damage |
| [`tools/retrieval`](tools/retrieval/README.md) | retrieval of trained skills that contain a new goal; skill-plan programs | 82/130 vs 17/130 on new tasks (text-level) |
| [`tools/weight_programs`](tools/weight_programs/README.md) | programmed weight edits: associations, appended units, task paths | task path 15/60 with old tasks protected |
| [`tools/analysis`](tools/analysis/README.md) | offline-lab helpers, activation banks, attention edits, gates | discovery tools |
| [`tools/evaluation`](tools/evaluation/README.md) | development panel, held-out learning curve | |

## Entry programs (programs/)

| program | use |
|---|---|
| `auto.py` | dispatcher: `*_lan` → `canon_v16`, `*_swap` → `place_bank8`, else the frozen VLA |
| `place_bank8.py` | one task-free program for swapped spatial layouts (129/240 held-out over 8 layouts) |
| `lexedit_live.py`, `lexfacts_mask.py` | in-network language fixes (text unchanged) |
| `dest_swap_kb.py` | internal knob controller (teacher for self-distillation) |
| `adapter.py` | attach a stored adapter (`STEER_ADAPTER=<name>`) |
| `swap_bank.py`, `compose_lan_bank8.py` | adapter retrieval; language × layout composition |

`canon_v12/14/15`, `place_bank`, `place_bank2`, `place_bank7`, `cf_reach`, `compose_lan_bank` stay because the entries above load
them by file name. `programs/adapt/` holds the alternative adaptation entries (`--entry library/programs/adapt/adapt_routed.py`).

## Rules for a run (agent)

1. Work in `../experiments/<YYYY-MM-DD>_<topic>/<suite>__<task>/` (copy `../experiments/_template/`). Program versions, lab
   scripts, weights and the run's README go there.
2. Only the latest, general version of a tool goes into `tools/<method>/`: arguments instead of copies, no task ids, a README row
   with evidence and the source (paper link, or the experiment that found it).
3. What worked, and when to use it, goes into `skills/` (update the matching file; link the experiment).
4. Imports: `from tools.<method> import <module>`. The `library/` folder is on `sys.path` for every program.

## History

The library before the 2026-12-15 restructure (all versions, dead ends, 300 MB of weights) is archived outside the repository
(`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`) and on GitHub at commit
[`64f8ff6`](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/steer/library).

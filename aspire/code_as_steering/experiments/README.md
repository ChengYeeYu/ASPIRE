# Experiments

One folder per run: `experiments/<YYYY-MM-DD>_<topic>/<suite>__<task>/` (copy [`_template/`](_template/README.md)). A run that
covers several tasks has one subfolder per task and a README at the topic level for what they share.

Each task folder holds:
- `README.md`: what went wrong, how it was fixed, the findings, and what was added to the library.
- `programs/`: every program version tried (`*_v1.py`, `*_v2.py`, ...). The latest version goes to `library/tools/<method>/`
  as ONE file (`run_<name>.py`, no imports of older versions); the versions stay here.
- `lab/`: the run's offline-lab scripts.
- `weights/`: adapters and edits trained in the run. **Not committed** (`.gitignore`); a weight that a promoted program needs is
  copied to `library/tools/<method>/assets/`.
- `results/`: the `summary.json` files that support the README.

## Past sessions (reconstructed on 2026-12-15)

| folder | focus | main held-out result |
|---|---|---|
| [`2026-10-26_s1_language-and-swap`](2026-10-26_s1_language-and-swap/README.md) | paraphrases (canon, lexical edits); first swap hybrids | 21 tasks promoted; goal_lan 7 1 → 29/30 |
| [`2026-10-27_s2_internal-destination`](2026-10-27_s2_internal-destination/README.md) | destination code at expert L0 | closed-form destination interface (gain 1.00 offline) |
| [`2026-10-30_s3_knobs-and-adapters`](2026-10-30_s3_knobs-and-adapters/README.md) | 8 knobs, internal controller, self-distillation | spatial_swap 2: 18/30 controller, 28/30 adapter |
| [`2026-10-31_s4_place-memory`](2026-10-31_s4_place-memory/README.md) | one task-free swap program | place_bank8 129/240 |
| [`2026-11-08_s5_meta-learning`](2026-11-08_s5_meta-learning/README.md) | new tasks by skill retrieval | 82/130 vs 17/130 |
| [`2026-12-07_s6_weight-programming`](2026-12-07_s6_weight-programming/README.md) | internal-only, one demo | LoRA recipe 59/120; associations 27/120 |
| [`2026-12-10_s7_weight-space-programming`](2026-12-10_s7_weight-space-programming/README.md) | circuits, task path, routing | routed LoRA 33/60 with no damage |

These sessions predate the per-task layout: each has the session README (the agent's summary) and its `JOURNAL.md`. Per-task
notes of sessions 1-3 are under the session 1 folder. Most of their code is archived (see `library/README.md`, History); the
version chains behind the current run programs are kept in `<session>/programs/` (canon in session 1, knobs/adapters in
session 3, place bank in session 4). These old files use the pre-2026-12-15 paths and are kept for reading, not running.

Other files: `curve.md` (held-out learning curve, `library/tools/evaluation/curve.py`), `panel.md` (development panel,
`library/tools/evaluation/panel.py`).

Other files: `operator_focus_s2-s7.md` (the operator's focus prompt per session), `activity/` (agent timelines).

# <YYYY-MM-DD>_<topic> / <suite>__<task>

Copy this folder to `experiments/<YYYY-MM-DD>_<topic>/<suite>__<task>/` at the start of a run. Keep this README short and
factual; numbers always with the episode range (dev 0-19 or held-out 20-49) and the frozen baseline.

## Target
- Task: `<suite> <task>`, instruction: "<instruction>"
- Frozen VLA: <k>/<n> (episodes <range>, replanning every <n> steps)
- Starting point from the library: <skills/... and tools/... tried first>

## What went wrong
Diagnosis of the frozen VLA (traces, internals, offline-lab experiments). One finding per bullet, with its evidence.

## What fixed it (or did not)
| version | change | dev result | note |
|---|---|---|---|
| `programs/v1.py` | | | |

## Result
- Best program: `programs/vN.py` → flattened into `library/tools/<method>/run_<name>.py`: yes / no
- Held-out (driver): <k>/30 vs frozen <k>/30, p = <p> (`library/INDEX.md` row)

## Findings
What a later run should know. Also copy the general ones into `library/skills/<file>.md`.

## Library changes
- `library/tools/<method>/<file>.py`: <new function or change> (README row updated)
- `library/skills/<file>.md`: <entry>

## Folder
```
programs/   every version tried (v1.py, v2.py, ...); the latest version goes to library/tools/<method>/ as one file
lab/        offline-lab scripts of this run (eNNN_*.py)
weights/    adapters / edits trained in this run (not committed: see experiments/README.md)
results/    summary.json files of the runs that matter
```

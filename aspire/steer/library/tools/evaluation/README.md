# tools/evaluation: is the library getting better?

| file | CLI | what |
|---|---|---|
| `panel.py` | `python library/tools/evaluation/panel.py <version>` / `table` | fixed 16-task development panel (episodes 0-4); each library version runs its own `programs/auto.py` in an isolated copy; table in `experiments/panel.md` |
| `curve.py` | `python library/tools/evaluation/curve.py` | held-out learning curve from `library/INDEX.md` per library version → `experiments/curve.md` |

Held-out verification itself is `scripts/verify.py` (harness): episodes 20-49, program vs frozen VLA with the same replanning
interval, one-sided Fisher test, row appended to `library/INDEX.md`.

Results so far: panel frozen 5/80 → 40-41/80 (v056-v092); held-out curve 120/810 → 551/810 over 27 tasks (end of session 4).

**Caveat.** Library versions before 2026-12-15 used `programs/candidates/auto.py`; `panel.py` now runs `programs/auto.py`, so
old versions from `outputs/library_versions/` need that path.

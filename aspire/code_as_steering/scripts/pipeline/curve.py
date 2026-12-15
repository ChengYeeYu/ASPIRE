"""Held-out learning curve from library/INDEX.md (operator paper target 4, complement of the dev panel): for each library version
that produced a verification row, the best verified held-out success per task so far (PROMOTED rows only; frozen otherwise),
summed over the tasks verified up to the end, with the number of tasks above the frozen VLA. Writes experiments/curve.md.
Operator tool: .venv/bin/python scripts/pipeline/curve.py. Results so far: 120/810 -> 551/810 over 27 tasks (end of session 4)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
rows = []
for line in (HERE / "library" / "INDEX.md").read_text().splitlines():
    m = re.match(r"\| (\S+) \| (\S+ \d+) \| (\d+)/30 \| (\d+)/30 \| [\d.]+ \| (PROMOTED|not promoted) \|(?: (v\d+) \|)?", line)
    if m and ("_lan" in m[2] or "_swap" in m[2]):          # perturbed suites only (trained-layout no-harm checks excluded)
        rows.append(dict(program=m[1], task=m[2], frozen=int(m[3]), prog=int(m[4]), promoted=m[5] == "PROMOTED", version=m[6] or "v000"))
tasks = sorted({r["task"] for r in rows})
frozen = {}
for r in rows:
    frozen.setdefault(r["task"], r["frozen"])
best = dict(frozen)
lines = ["# Held-out learning curve (from INDEX.md; best PROMOTED held-out result per task so far, frozen otherwise)", "",
         f"{len(tasks)} tasks ever verified; frozen total {sum(frozen.values())}/{30 * len(tasks)}", "",
         "| version | new verified result | tasks above frozen | total held-out successes /%d |" % (30 * len(tasks)), "|---|---|---|---|"]
for r in rows:
    if r["promoted"] and r["prog"] > best[r["task"]]:
        best[r["task"]] = r["prog"]
    lines.append(f"| {r['version']} | {r['program']} {r['task']} {r['prog']}/30{'' if r['promoted'] else ' (n.s.)'} | "
                 f"{sum(best[t] > frozen[t] for t in tasks)} | {sum(best.values())} |")
(HERE / "experiments" / "curve.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[-8:]))

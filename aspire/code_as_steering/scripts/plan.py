#!/usr/bin/env python3
"""The order of the main run, its progress, and the next job.   python scripts/plan.py [--run main]"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABL  # noqa: E402


def load_tasks() -> list[dict]:
    return json.loads((ABL / "tasks.json").read_text())["tasks"]


def sessions(tasks: list[dict]) -> list[tuple[str, dict]]:
    """Both arms of a task run back to back; the arm that goes first alternates over the six tasks."""
    out = []
    for k, t in enumerate(tasks):
        out += [(arm, t) for arm in (("lib", "nolib") if k % 2 == 0 else ("nolib", "lib"))]
    return out


def folder(run: str, arm: str, t: dict) -> Path:
    return ABL / "runs" / run / f"{t['phase']}__{t['suite']}__{t['task']}__{arm}"


def status(run: str, arm: str, t: dict) -> dict:
    f = folder(run, arm, t) / "state.json"
    return json.loads(f.read_text()) if f.exists() else {"status": "not started", "attempts": [], "agent_s": 0}


def finished(run: str, arm: str, t: dict) -> bool:
    return (ABL / "packed" / run / f"{folder(run, arm, t).name}.tgz").exists()


def steps(run: str) -> list[tuple[str, bool]]:
    """(command, finished) for the whole run, in order."""
    todo = sessions(load_tasks())
    line = lambda arm, t: f"RUN={run} PHASE={t['phase']} ARM={arm} SUITE={t['suite']} TASK={t['task']} FROZEN={t['frozen']} sbatch tc1/03_session.sh"
    out = [(line(arm, t), finished(run, arm, t)) for arm, t in todo if t["phase"] == "ablation"]
    out.append((f"RUN={run} sbatch tc1/04_merge.sh", (ABL / "runs" / run / "library_merged").exists()))
    out += [(line(arm, t), finished(run, arm, t)) for arm, t in todo if t["phase"] == "heldout"]
    return out + [(f"RUN={run} sbatch tc1/05_heldout.sh", (ABL / "heldout" / run / "DONE").exists())]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main")
    a = p.parse_args()
    for arm, t in sessions(load_tasks()):
        s = status(a.run, arm, t)
        scores = ", ".join(str(x["practice"]) for x in s["attempts"]) or "-"
        print(f"{t['phase']:<9} {t['suite']:<17} {t['task']}  {arm:<6} {s['status']:<12} agent {s['agent_s'] / 60:>5.1f} min  practice {scores}")
    left = [c for c, done in steps(a.run) if not done]
    print("next: " + (left[0] if left else "nothing; run scripts/report.py and scripts/audit.py"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

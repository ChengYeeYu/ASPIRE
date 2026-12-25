#!/usr/bin/env python3
"""Held-out test (30 starting states nobody practised on) of every checkpoint program and of the frozen policy. Resumable.
Refuses to start before all sessions of the run are finished.   python scripts/heldout.py --run main"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABL, CONFIG, RESUBMIT, JobEnding, install_signal_handlers, run_evaluation  # noqa: E402
from plan import finished, folder, load_tasks, sessions  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main")
    a = p.parse_args()
    install_signal_handlers()
    tasks = load_tasks()
    waiting = [folder(a.run, arm, t).name for arm, t in sessions(tasks) if not finished(a.run, arm, t)]
    if waiting:
        raise SystemExit("sessions not finished: " + ", ".join(waiting))
    root, eps = ABL / "heldout" / a.run, CONFIG["heldout_episodes"]
    empty = ABL / "empty_library"
    empty.mkdir(parents=True, exist_ok=True)
    try:
        for t in tasks:
            run_evaluation(root / "frozen", [f"{t['suite']}:{t['task']}"], eps, empty)
        for arm, t in sessions(tasks):
            d = folder(a.run, arm, t)
            points = json.loads((d / "results.json").read_text())["checkpoints"].values()
            for n, lib in sorted({(c["program"], c["library"]) for c in points if c["program"] is not None}):
                print(f"{d.name} program {n}", flush=True)
                run_evaluation(root / d.name / str(n), [f"{t['suite']}:{t['task']}"], eps, d / "libraries" / lib, d / "attempts" / str(n) / "submission")
    except JobEnding:
        print("== UNFINISHED: submit the same command again")
        return RESUBMIT
    (root / "DONE").touch()
    print("== HELD-OUT TESTS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

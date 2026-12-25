#!/usr/bin/env python3
"""Frozen policy on every task of the four suites, 10 practice starting states each. Resumable. -> <ABL_HOME>/baselines/"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABL, CONFIG, RESUBMIT, JobEnding, install_signal_handlers, run_evaluation  # noqa: E402

SUITES = ("libero_10", "libero_10_lan", "libero_10_swap", "libero_10_object")


def main() -> int:
    install_signal_handlers()
    suites = sys.argv[1:] or SUITES
    empty = ABL / "empty_library"
    empty.mkdir(parents=True, exist_ok=True)
    try:
        run_evaluation(ABL / "baselines", [f"{s}:{i}" for s in suites for i in range(10)], CONFIG["practice_episodes"], empty)
    except JobEnding:
        print("== UNFINISHED: submit the same command again")
        return RESUBMIT
    print("== BASELINES DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

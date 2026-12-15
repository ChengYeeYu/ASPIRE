#!/usr/bin/env python3
"""Verify a steering program on held-out initial states (episodes 20-49) against the frozen VLA; record it in library/INDEX.md.

  .venv/bin/python scripts/pipeline/verify.py --program experiments/<run>/<suite>__<task>/programs/v3.py --suite libero_goal_lan --task 4

Appends one row to library/INDEX.md with the program's path, so the row points to the experiment that made it. Verdict PROMOTED =
better than the frozen VLA at the 5% level (one-sided Fisher exact test). Nothing is copied: the agent then puts the general
version into library/tools/<method>/ itself (see library/README.md).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parents[2]
PY = str(HERE / ".venv" / "bin" / "python")


def heldout(program: str, suite: str, task: int, extra: list[str]) -> dict:
    name = "none" if program == "none" else Path(program).stem
    f = HERE / "outputs" / "programs" / name / f"{suite}__{task}" / "summary_heldout.json"
    if not f.exists():
        subprocess.run([PY, "scripts/pipeline/run_program.py", "--program", program, "--suite", suite, "--task", str(task),
                        "--episodes", "20-49", "--heldout", *extra], cwd=HERE, check=True)
    return json.loads(f.read_text())


def replan_steps(program: str, override: int | None) -> int | None:
    """The program's replanning interval (N_ACTION_STEPS), read from its source without importing it."""
    if override:
        return override
    try:                                                     # load it as run_program.py does (wrappers exec other files)
        sys.path[:0] = [str(HERE), str(HERE / "library")]
        from harness.library import load_program
        return getattr(load_program(program), "N_ACTION_STEPS", None)
    except Exception:
        m = re.search(r"^N_ACTION_STEPS\s*=\s*(\d+)", Path(program).read_text(), re.M)
        return int(m.group(1)) if m else None


def frozen_program(n: int | None) -> str:
    """The frozen arm with the same replanning interval as the program (a no-op program), or 'none' for the default 50."""
    if not n or n == 50:
        return "none"
    f = HERE / "outputs" / "controls" / f"frozen{n}.py"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f'"""Control: the frozen VLA, no intervention, replanning every {n} steps."""\n'
                     f'DESCRIPTION = "frozen VLA, {n}-step replanning (control)"\nN_ACTION_STEPS = {n}\n\n\n'
                     f'def setup(ctx):\n    pass\n')
    return str(f.relative_to(HERE))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--program", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--n-action-steps", type=int)
    p.add_argument("--library-version", default="-", help="library version the program was written with")
    a = p.parse_args()
    extra = ["--n-action-steps", str(a.n_action_steps)] if a.n_action_steps else []
    # the frozen arm replans as often as the program, so only the intervention differs (before 2026-11-01 it always used 50)
    base = heldout(frozen_program(replan_steps(a.program, a.n_action_steps)), a.suite, a.task, [])
    prog = heldout(a.program, a.suite, a.task, extra)
    n = len(base["episodes"])
    kb, kp = sum(e["success"] for e in base["episodes"]), sum(e["success"] for e in prog["episodes"])
    pval = fisher_exact([[kp, n - kp], [kb, n - kb]], alternative="greater").pvalue
    verdict = "PROMOTED" if pval < 0.05 and kp > kb else "not promoted"
    prog_path = Path(a.program).resolve()
    shown = prog_path.relative_to(HERE) if prog_path.is_relative_to(HERE) else prog_path
    line = f"| {shown} | {a.suite} {a.task} | {kb}/{n} | {kp}/{n} | {pval:.3f} | {verdict} | {a.library_version} |"
    index = HERE / "library" / "INDEX.md"
    if not index.exists():
        index.write_text("# Steering library\n\nHeld-out initial states 20-49; frozen VLA vs program; one-sided Fisher exact test.\n\n"
                         "| program | task | frozen | program | p | verdict | library |\n|---|---|---|---|---|---|---|\n")
    with index.open("a") as f:
        f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()

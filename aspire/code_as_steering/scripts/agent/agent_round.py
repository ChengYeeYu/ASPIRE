#!/usr/bin/env python3
"""One agent round on a target task: a Claude session (tmux) searches for a steering program on development episodes, then
the best program is verified on held-out episodes (scripts/pipeline/verify.py). Procedure (prompts/agent.md): 3 candidates, up to
--repairs repairs from traces, then the agent updates library/tools/<method>/ (code), library/skills/ (what worked) and its
experiment folder experiments/<today>_round/<suite>__<task>/ (versions, findings). The agent writes BEST (program path) there.

  .venv/bin/python scripts/agent/agent_round.py --suite libero_goal_lan --task 4 --repairs 6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from harness.rollout import load_task  # noqa: E402

def trained_suite(suite: str) -> str | None:
    for marker in ("_lan", "_swap", "_object", "_with_", "_env", "_task"):
        if marker in suite:
            return suite.split(marker)[0]
    return None


def suite_is_language(suite: str) -> bool:
    return suite.endswith("_lan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--repairs", type=int, default=6)
    p.add_argument("--hours", type=float, default=4)
    a = p.parse_args()
    task = load_task(a.suite, a.task)
    trained = trained_suite(a.suite)
    if suite_is_language(a.suite):
        hint = (f"none to use: this is a paraphrased-instruction task, so you must not use its original wording (no benchmark task "
                f"name, no {trained} recording or language of task {a.task}, no instruction you know from LIBERO for it). Other "
                f"tasks of {trained} and other suites are fine as general knowledge")
    else:
        hint = f"the same task id in {trained}" if trained else "none"
    text = (HERE / "prompts" / "agent.md").read_text()
    run = HERE / "experiments" / f"{time.strftime('%Y-%m-%d')}_round" / f"{a.suite}__{a.task}"
    (run / "programs").mkdir(parents=True, exist_ok=True)
    for k, v in {"SUITE": a.suite, "TASK": str(a.task), "INSTRUCTION": task.instruction, "REPAIRS": str(a.repairs),
                 "TRAINED_HINT": hint, "RUN_DIR": str(run.relative_to(HERE))}.items():
        text = text.replace("{{" + k + "}}", v)
    best = run / "BEST"
    best.unlink(missing_ok=True)
    prompt = HERE / "outputs" / f"agent_{a.suite}__{a.task}.md"
    prompt.parent.mkdir(parents=True, exist_ok=True)
    prompt.write_text(text)
    session = f"steer-{a.suite}-{a.task}"
    subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
    cmd = (f"unset ANTHROPIC_API_KEY; export MUJOCO_GL=egl PATH=$HOME/.local/bin:$PATH; "
           f"claude --model claude-opus-5-5 \"$(cat {prompt})\"; bash")
    subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(HERE), cmd], check=True)
    deadline = time.time() + a.hours * 3600
    while not best.exists():
        if time.time() > deadline:
            raise SystemExit(f"no {best.name} after {a.hours} h")
        time.sleep(30)
    subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
    program = best.read_text().strip()
    if program and program != "none":
        subprocess.run([str(HERE / ".venv" / "bin" / "python"), "scripts/pipeline/verify.py", "--program", program,
                        "--suite", a.suite, "--task", str(a.task)], cwd=HERE, check=True)
    else:
        print("the agent found nothing better than the frozen VLA")


if __name__ == "__main__":
    os.environ.pop("ANTHROPIC_API_KEY", None)
    main()

#!/usr/bin/env python3
"""Run the research agent (prompts/explorer.md) unattended for some hours, and verify the programs it submits.

  .venv/bin/python scripts/agent/explore.py --hours 8 [--run-dir experiments/<YYYY-MM-DD>_<topic>]

The agent works in a tmux session (steer-explorer) and writes its run into --run-dir (default experiments/<today>_explore):
JOURNAL.md, one <suite>__<task>/ folder per target. When its session ends before the deadline it is restarted with a note to
continue from that JOURNAL.md. Every minute the driver looks for outputs/verify_requests/VERIFY_<suite>__<task>__* files (each
holds a program path) and verifies each on held-out episodes (scripts/pipeline/verify.py), which appends to library/INDEX.md.
The driver also reads the session screen: it answers the folder trust dialog of a new working folder, and it logs
"USAGE LIMIT" when the Claude usage limit stops the agent (the agent then waits; its hours keep running).
Log: outputs/explore.log.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.versions import snapshot  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
QUEUE = HERE / "outputs" / "verify_requests"
RUN_DIR = HERE / "experiments" / f"{time.strftime('%Y-%m-%d')}_explore"
SESSION = "steer-explorer"
LOG = HERE / "outputs" / "explore.log"
ENDED = HERE / "outputs" / "explorer_ended"         # touched by the tmux command when claude exits


def log(msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def start(model: str, resume: bool, permission_mode: str | None = None) -> None:
    run = RUN_DIR.relative_to(HERE)
    prompt = HERE / "outputs" / "explorer_prompt.md"
    text = (HERE / "prompts" / "explorer.md").read_text()
    extra = HERE / "prompts" / "explorer_extra.md"          # per-run additions (e.g. the targets of a comparison arm)
    if extra.exists():
        text += "\n" + extra.read_text()
    text = text.replace("{{RUN_DIR}}", str(run))
    if resume:
        text += (f"\nRESUME: an earlier session of yours ended. Read {run}/JOURNAL.md, library/INDEX.md and "
                 "library/README.md first and continue the most promising line of work.\n")
    prompt.write_text(text)
    subprocess.run(["tmux", "kill-session", "-t", SESSION], capture_output=True)
    ENDED.unlink(missing_ok=True)
    cmd = (f"unset ANTHROPIC_API_KEY; export MUJOCO_GL=egl PATH=$HOME/.local/bin:$PATH; "
           f"claude --model {model}{f' --permission-mode {permission_mode}' if permission_mode else ''} \"$(cat {prompt})\"; "
           f"touch {ENDED}; bash")
    subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(HERE), cmd], check=True)
    log(f"explorer session started ({'resume' if resume else 'fresh'})")
    for _ in range(24):                                  # a new folder shows the trust dialog first: answer it (2 min max)
        time.sleep(5)
        if check_screen(answer_trust=True):
            break
    time.sleep(10)
    lines = [ln.strip() for ln in screen().splitlines() if ln.strip() and not set(ln.strip()) <= set("─━-")]
    log(f"screen after start: {' | '.join(lines[-4:])[:300]}")          # a dialog that blocks the agent shows here


def screen() -> str:
    r = subprocess.run(["tmux", "capture-pane", "-p", "-t", SESSION], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


LIMIT_SEEN = False


def check_screen(answer_trust: bool = False) -> bool:
    """Log when the usage limit stops the agent. With answer_trust (only just after start): answer the folder trust dialog,
    True when answered."""
    global LIMIT_SEEN
    text = screen()
    if answer_trust and "trust this folder" in text:
        subprocess.run(["tmux", "send-keys", "-t", SESSION, "Down", "Enter"], capture_output=True)
        log("folder trust dialog answered (Yes, I trust this folder)")
        return True
    limited = bool(re.search(r"usage limit|limit reached|limit will reset", text, re.IGNORECASE))
    if limited and not LIMIT_SEEN:
        last = [ln.strip() for ln in text.splitlines() if re.search(r"limit", ln, re.IGNORECASE)][-1:]
        log(f"USAGE LIMIT: the agent is stopped until the limit resets ({' '.join(last)[:200]})")
    elif LIMIT_SEEN and not limited:
        log("usage limit message gone")
    LIMIT_SEEN = limited
    return False


def alive() -> bool:
    """True while claude runs inside the session (the session itself stays open after it exits)."""
    exists = subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0
    return exists and not ENDED.exists()


def verify_requests() -> None:
    for req in sorted(QUEUE.glob("VERIFY_*")):
        try:
            program = req.read_text().strip()
        except FileNotFoundError:                            # the agent withdrew the request meanwhile
            continue
        try:
            suite, task, _ = req.name[len("VERIFY_"):].split("__", 2)
        except ValueError:
            log(f"bad request name {req.name}")
            req.rename(req.with_name("BAD_" + req.name))
            continue
        version = snapshot(f"verify {Path(program).stem} on {suite} {task}")
        log(f"verifying {program} on {suite} {task} (library {version})")
        r = subprocess.run([str(HERE / ".venv" / "bin" / "python"), "scripts/pipeline/verify.py", "--program", program,
                            "--suite", suite, "--task", task, "--library-version", version], cwd=HERE, capture_output=True, text=True)
        log((r.stdout.strip().splitlines() or ["(no output)"])[-1] if r.returncode == 0 else f"verify failed: {r.stderr[-300:]}")
        if req.exists():
            req.rename(req.with_name("DONE_" + req.name))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--max-restarts", type=int, default=5)
    p.add_argument("--permission-mode", help="passed to claude (unattended runs need one that never asks)")
    p.add_argument("--session", default=SESSION, help="tmux session name (one per concurrent explorer)")
    p.add_argument("--run-dir", type=Path, default=RUN_DIR, help="experiments/<YYYY-MM-DD>_<topic> folder of this run")
    a = p.parse_args()
    globals()["SESSION"] = a.session
    globals()["RUN_DIR"] = (HERE / a.run_dir).resolve()
    os.environ.pop("ANTHROPIC_API_KEY", None)
    QUEUE.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    deadline, restarts = time.time() + a.hours * 3600, 0
    if alive():
        log("explorer session already running; attaching")
    else:
        start(a.model, resume=(RUN_DIR / "JOURNAL.md").exists(), permission_mode=a.permission_mode)
    last_snapshot = 0.0
    while time.time() < deadline:
        verify_requests()
        check_screen()
        if time.time() - last_snapshot > 900:                # a version every 15 min when the library changed
            v = snapshot("periodic")
            last_snapshot = time.time()
            log(f"library {v}")
        if not alive():
            if restarts >= a.max_restarts:
                log("explorer ended too often; stopping")
                break
            restarts += 1
            start(a.model, resume=True, permission_mode=a.permission_mode)
        time.sleep(60)
    subprocess.run(["tmux", "send-keys", "-t", SESSION, "Escape"], capture_output=True)
    log("deadline reached; explorer stopped (session kept for inspection)")
    verify_requests()
    log(f"final library {snapshot('end of exploration')}")


if __name__ == "__main__":
    main()

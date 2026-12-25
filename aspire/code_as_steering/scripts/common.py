"""Shared pieces: settings, state files, running Claude turns, running evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

import sandbox

CODE = Path(__file__).resolve().parents[1]                      # exported aspire/code_as_steering
CONFIG = json.loads((CODE / "scripts" / "config.json").read_text())
ABL = Path(os.environ.get("ABL_HOME", Path.home() / "ablation"))
JOB_END = float(os.environ.get("JOB_END", time.time() + 5.75 * 3600))   # epoch second at which this job must stop
RESUBMIT = 75                                                  # exit code: unfinished, submit the same command again
TICK = float(os.environ.get("ABL_TICK", 15))
LIMIT = re.compile(r"usage limit|limit reached|hit your .{0,40}limit|out of (extra )?usage|limit will reset", re.I)
NO_TOOLS = "Agent,Task,AskUserQuestion,ScheduleWakeup,CronCreate,CronDelete,CronList,EnterPlanMode,ExitPlanMode,EnterWorktree,SendMessage,ListAgents,Workflow,Monitor"
STOP = threading.Event()


class JobEnding(Exception):
    """The job's wall time is nearly used, or SLURM asked it to stop. State is saved."""


class Infrastructure(Exception):
    """The evaluator failed for a reason that is not the program."""


def install_signal_handlers() -> None:
    for s in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(s, lambda *_: STOP.set())


def job_left() -> float:
    return 0.0 if STOP.is_set() else JOB_END - time.time()


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)


def files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in files(root):
        h.update(str(p.relative_to(root)).encode() + b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def copy_tree(src: Path, dest: Path) -> None:
    """Copy through a temporary name, so a killed job never leaves half a copy under the final name."""
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)


# ---- Claude ----------------------------------------------------------------------------------------------------------

REAL_CREDENTIALS = Path.home() / ".claude" / ".credentials.json"


def usable(p: Path) -> bool:
    """False for a missing login file, and for one that Claude has blanked after a failed refresh."""
    try:
        login = json.loads(p.read_text()).get("claudeAiOauth")
    except (OSError, ValueError, AttributeError):
        return False
    return not isinstance(login, dict) or bool(login.get("accessToken") and login.get("expiresAt") != 0)


def newer(a: Path, b: Path) -> bool:
    return usable(a) and (not usable(b) or a.stat().st_mtime > b.stat().st_mtime)


def sync_credentials(claude_dir: Path) -> None:
    """The login is refreshed during a session, and the old one then stops working: keep the newest copy on both sides."""
    mine = claude_dir / ".credentials.json"
    for src, dest in ((mine, REAL_CREDENTIALS), (REAL_CREDENTIALS, mine)):
        if newer(src, dest):
            tmp = dest.with_name(dest.name + ".tmp")
            shutil.copy2(src, tmp)
            tmp.chmod(0o600)
            tmp.replace(dest)


def drop_credentials(claude_dir: Path) -> None:
    sync_credentials(claude_dir)
    (claude_dir / ".credentials.json").unlink(missing_ok=True)


def claude_turn(work: Path, claude_dir: Path, session: dict, message: str, limit: float, events: Path, on_tick=lambda used: None) -> tuple[str, float]:
    """One Claude turn of at most `limit` seconds. Returns (how it ended, seconds used).

    how: 'ended' (the agent finished its turn), 'time' (limit used), 'job' (the job is ending), 'usage' (Claude usage limit),
    'error' (the API or the program failed). `session` holds {"id", "started"}; a started session is continued.
    Every event is stored with its arrival time."""
    sync_credentials(claude_dir)
    how_session = ["--resume", session["id"]] if session["started"] else ["--session-id", session["id"]]
    cmd = sandbox.agent(work, claude_dir, ["claude", "-p", "--model", CONFIG["model"], "--effort", CONFIG["effort"], "--permission-mode",
                                           CONFIG["permission_mode"], "--output-format", "stream-json", "--verbose", "--strict-mcp-config",
                                           "--disallowedTools", NO_TOOLS, *how_session])
    final, waited, finished_at = {}, 0.0, None
    err = events.with_name("claude_stderr.log")
    with err.open("a") as err_f:
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True, start_new_session=True)

        def read() -> None:
            nonlocal waited, finished_at
            with events.open("a") as f:
                f.write(json.dumps({"ts": t0, "ev": {"type": "driver", "message": message}}) + "\n")
                for line in proc.stdout:
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    f.write(json.dumps({"ts": time.time(), "ev": ev}) + "\n")
                    f.flush()
                    if ev.get("type") == "system" and ev.get("subtype") == "init":
                        session["started"] = True
                    if ev.get("type") == "system" and ev.get("subtype") == "api_retry":
                        waited += float(ev.get("retry_delay_ms") or 0) / 1000
                    if ev.get("type") == "result":
                        final.update(ev)
                        finished_at = time.time()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            proc.stdin.write(message)
            proc.stdin.close()
        except BrokenPipeError:
            pass
        how, last_tick = None, 0.0
        used = lambda: max(0.0, (finished_at or time.time()) - t0 - waited)
        while proc.poll() is None:
            if finished_at is None and used() >= limit:
                how = "time"
            elif job_left() <= 60:
                how = "job"
            elif finished_at is not None and time.time() - finished_at > 30:      # the turn is over; do not wait for leftovers
                break
            if how:
                break
            if time.time() - last_tick >= TICK:
                on_tick(used())
                last_tick = time.time()
            time.sleep(min(1.0, TICK))
        if proc.poll() is None:
            stop_group(proc)
        reader.join(timeout=20)
        spent = min(used(), limit) if how == "time" else used()
    sync_credentials(claude_dir)
    if how is None:
        text = str(final.get("result", "")) + (err.read_text()[-2000:] if not final else "")
        bad = not final or final.get("is_error") or proc.returncode not in (0, None, -signal.SIGTERM, -signal.SIGKILL)
        how = "ended" if not bad else ("usage" if LIMIT.search(text) else "error")
        if how == "error" and re.search(r"failed to authenticate|not logged in|please run /login", text, re.I):
            raise RuntimeError("Claude is not logged in on this machine. Run `claude` on the head node, log in with /login, then submit the same command again")
        if how == "error" and re.search(r"no conversation found|session id .{0,60}already in use", text + str(final.get("errors", "")), re.I):
            session.update(id=str(uuid.uuid4()), started=False)      # nothing was saved under this id: start afresh
    return how, spent


def stop_group(proc: subprocess.Popen) -> None:
    for s, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
        try:
            os.killpg(proc.pid, s)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


# ---- evaluation --------------------------------------------------------------------------------------------------------

def run_evaluation(out: Path, tasks: list[str], episodes: str, library: Path, program: Path | None = None, save: bool = False,
                   stop_on_crash: bool = False, start_only: bool = False) -> str:
    """'done' or 'crash' (the program's fault, see out/crash.json). A killed run continues from its finished episodes."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "crash.json").unlink(missing_ok=True)
    args = ["--tasks", *tasks, "--episodes", episodes, "--episode-timeout", str(CONFIG["episode_timeout_s"])]
    args += ["--program", str(sandbox.WORK / "submission" / "program.py") if program else "none"]
    args += ["--save"] * save + ["--stop-on-crash"] * stop_on_crash + ["--start-only"] * start_only
    for attempt in range(3):
        scratch = out.with_name(out.name + ".scratch")
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir()
        shutil.copytree(library, scratch / "library")
        if program:
            shutil.copytree(program, scratch / "submission")
        cmd = sandbox.evaluation(CODE / "harness", scratch / "library", CODE / "scripts" / "evaluate.py", out, args, scratch / "submission" if program else None)
        with (out / "evaluate.log").open("a") as f:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                if job_left() <= 60:
                    stop_group(proc)
                    shutil.rmtree(scratch, ignore_errors=True)
                    raise JobEnding
                time.sleep(min(1.0, TICK))
        shutil.rmtree(scratch, ignore_errors=True)
        if proc.returncode == 0:
            return "done"
        if (out / "crash.json").exists():
            return "crash"
        print(f"evaluator failed with code {proc.returncode} (try {attempt + 1}); see {out}/evaluate.log", flush=True)
    raise Infrastructure(f"the evaluator failed 3 times; see {out}/evaluate.log")

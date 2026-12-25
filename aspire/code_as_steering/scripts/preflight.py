#!/usr/bin/env python3
"""Checks on a GPU node before any real run: sandboxes, policy, simulator, library, Claude, resuming. About 30 min.
Uses libero_10_lan 1, which is not in the experiment."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import sandbox  # noqa: E402
from common import ABL, REAL_CREDENTIALS, claude_turn, copy_tree, drop_credentials, run_evaluation  # noqa: E402

TASK = "libero_10_lan:1"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail[:400]}]" if detail else ""), flush=True)
    return bool(ok)


def inside(work: Path, claude: Path, script: str, timeout: int = 600) -> str:
    r = subprocess.run(sandbox.agent(work, claude, ["bash", "-c", script]), capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def program(root: Path, name: str, text: str) -> Path:
    d = root / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "program.py").write_text(text)
    return d


def summary(out: Path) -> dict:
    return json.loads((out / TASK.replace(":", "__") / "summary.json").read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--nolib", type=Path, required=True)
    a = p.parse_args()
    root = ABL / "preflight"
    shutil.rmtree(root, ignore_errors=True)
    work, claude, empty = root / "work", root / "claude", root / "empty"
    for d in (work, claude, empty):
        d.mkdir(parents=True)

    d = subprocess.run(["diff", "-rq", "-x", "__pycache__", str(a.lib), str(a.nolib)], capture_output=True, text=True).stdout.strip().splitlines()
    check("branches differ only in library/", all("library" in x for x in d) and d, "; ".join(d))
    check("no-library branch has an empty library", not common.files(a.nolib / "library"))

    # ---- simulator side
    t0 = time.time()
    run_evaluation(root / "start", [TASK], "0", empty, start_only=True)
    check("start observation", (root / "start" / "start.npz").exists() and (root / "start" / "agentview.png").exists(), f"{time.time() - t0:.0f} s")
    how = run_evaluation(root / "frozen", [TASK], "0-1", empty)
    s = summary(root / "frozen")
    check("frozen policy, 2 episodes", how == "done" and s["n"] == 2, f"{s['successes']}/2, seconds {[e['seconds'] for e in s['episodes']]}")
    example = program(root, "p_example", (a.lib / "examples" / "example_program.py").read_text())
    how = run_evaluation(root / "example", [TASK], "0", empty, example, save=True)
    s = summary(root / "example")
    check("example program with recordings", how == "done" and "error" not in s["episodes"][0] and (root / "example" / TASK.replace(":", "__") / "episode_0.npz").exists(),
          str(s["episodes"][0]))
    bad = program(root, "p_crash", "def setup(ctx):\n    raise ValueError('planned')\n")
    check("a crashing program is recognised", run_evaluation(root / "crash", [TASK], "0", empty, bad, stop_on_crash=True) == "crash")
    probe = program(root, "p_probe", "import os, socket\n\ndef setup(ctx):\n    ctx.log('home', sorted(os.listdir('/home/agent')))\n    try:\n"
                    "        socket.create_connection(('1.1.1.1', 443), 5); net = True\n    except OSError:\n        net = False\n"
                    f"    ctx.log('net', net)\n    ctx.log('repo', os.path.exists({str(Path.home() / 'ASPIRE-steer/aspire/code_as_steering/library')!r}))\n"
                    "    ctx.log('library', sorted(os.listdir('/home/agent/work/library')))\n")
    run_evaluation(root / "probe", [TASK], "0", empty, probe, save=True)
    f = root / "probe" / TASK.replace(":", "__") / "episode_0.json"
    logs = {x["key"]: x["value"] for x in json.loads(f.read_text())["trace"]["log"]} if f.exists() else {}
    check("evaluation sandbox: no network, no repository, empty library", logs.get("net") is False and logs.get("repo") is False and logs.get("library") == [], str(logs))
    canon = program(root, "p_canon", (a.lib / "library" / "tools" / "language" / "run_canon.py").read_text())
    t0 = time.time()
    how = run_evaluation(root / "library", [TASK], "0", a.lib / "library", canon, save=True)
    s = summary(root / "library")
    check("a library program runs with the library", how == "done" and "error" not in s["episodes"][0], f"{time.time() - t0:.0f} s, {s['episodes'][0]}")

    # ---- agent side
    copy_tree(a.nolib / "harness", work / "harness")
    copy_tree(root / "start", work / "start")
    (work / "library").mkdir()
    seen = inside(work, claude, f"ls -A /home /home/agent {Path.home()} {Path.home()}/ASPIRE-steer/aspire/code_as_steering /tc1share1 /scratch-shared 2>&1; ls -A {Path.home()}/ASPIRE 2>&1; echo END")
    leaks = [w for w in ("steer_compare", "ablation", ".claude", ".ssh", "library\n", "ASPIRE\n", "archive") if w in seen]
    check("agent sandbox hides the repository, other runs and the home folder", not leaks and "END" in seen, f"leaks {leaks}; {seen}")
    slurm = inside(work, claude, "source /etc/profile >/dev/null 2>&1; module load slurm 2>/dev/null; squeue 2>&1 | head -3; ls /run | head")
    check("agent sandbox cannot reach SLURM", "JOBID" not in slurm, slurm)
    lab = inside(work, claude, "python - <<'P'\nfrom harness.rollout import Policy\nfrom harness.lab import Lab\nimport torch\nlab = Lab(Policy())\nep = lab.load('start/start.npz')\n"
                 "print('CHUNK', lab.chunk(ep.obs(0), ep.instruction).shape, torch.cuda.get_device_name(0))\ntry:\n    import libero.libero, robosuite\n    print('SIMULATOR PRESENT')\nexcept ImportError as e:\n    print('NO SIMULATOR')\nP")
    check("offline lab works in the agent sandbox, simulator absent", "CHUNK (50, 7)" in lab and "NO SIMULATOR" in lab, lab[-400:])
    session = {"id": str(uuid.uuid4()), "started": False}
    how, spent = claude_turn(work, claude, session, "This is a check of the setup. 1. Remember the word 'pelican'. 2. With Bash run `python -c \"print(6*7)\"` and write its output to answer.txt. "
                             "3. Use WebSearch for 'SmolVLA' and write the first result's URL to web.txt. 4. Create submission/program.py containing `def setup(ctx): pass`. Then end your turn.",
                             600, root / "events.jsonl")
    read = lambda n: (work / n).read_text().strip() if (work / n).exists() else ""
    check("Claude works in the sandbox (Bash, Write, web)", how == "ended" and "42" in read("answer.txt") and "http" in read("web.txt") and (work / "submission/program.py").exists(),
          f"{how}, {spent:.0f} s, answer {read('answer.txt')!r}, web {read('web.txt')!r}")
    how, spent = claude_turn(work, claude, session, "Write the word you were asked to remember to word.txt, then end your turn.", 300, root / "events.jsonl")
    check("a Claude session continues in a new process", how == "ended" and "pelican" in read("word.txt").lower(), f"{how}, {spent:.0f} s")
    how, spent = claude_turn(work, claude, session, "Run `sleep 300` with Bash, then end your turn.", 40, root / "events.jsonl")
    check("the clock stops a turn", how == "time" and spent == 40, f"{how}, {spent:.0f} s")
    how, spent = claude_turn(work, claude, session, "Write 'again' to again.txt, then end your turn.", 300, root / "events.jsonl")
    check("the session continues after being stopped", how == "ended" and "again" in read("again.txt"), f"{how}, {spent:.0f} s")
    events = (root / "events.jsonl").read_text()
    models = set(re.findall(r'"model": ?"(claude[^"]+)"', events))
    check("the configured model answers", any(m.startswith(common.CONFIG["model"]) for m in models), str(models))
    drop_credentials(claude)
    check("login kept, session copy removed", REAL_CREDENTIALS.exists() and not (claude / ".credentials.json").exists())

    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"== PREFLIGHT {'PASSED' if not bad else 'FAILED: ' + '; '.join(bad)} ({len(RESULTS) - len(bad)}/{len(RESULTS)})")
    return 1 if bad else 0


if __name__ == "__main__":
    common.install_signal_handlers()
    sys.exit(main())

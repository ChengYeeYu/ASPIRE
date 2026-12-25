"""End-to-end tests of the control script with the real sandbox, a scripted agent and a stub simulator (no GPU, no Claude).
  ABL_BWRAP=<bwrap> python3 tests/test_session.py"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
STUB_EVAL = r'''
import argparse, json, re, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for f in ("root", "program", "episodes", "out", "episode-timeout"): p.add_argument("--" + f)
p.add_argument("--tasks", nargs="+")
for f in ("save", "stop-on-crash", "start-only"): p.add_argument("--" + f, action="store_true")
a = p.parse_args(); out = Path(a.out); suite, task = a.tasks[0].rsplit(":", 1)
if a.start_only:
    (out / "task.json").write_text(json.dumps({"instruction": "do it"})); (out / "start.npz").write_text("x"); sys.exit(0)
text = Path(a.program).read_text() if a.program != "none" else "SCORE=0"
if "CRASH" in text:
    (out / "crash.json").write_text(json.dumps({"where": "episode 0", "traceback": "Boom"})); sys.exit(3)
lo, _, hi = a.episodes.partition("-"); eps = list(range(int(lo), int(hi or lo) + 1)); score = int(re.search(r"SCORE=(\d+)", text).group(1))
d = out / f"{suite}__{task}"; d.mkdir(exist_ok=True); log = d / "episodes.jsonl"
done = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
for e in eps[len(done):]:
    if "SLOW" in text: time.sleep(0.6)
    done.append({"episode": e, "success": e - eps[0] < score, "steps": 5, "seconds": 0.1})
    with log.open("a") as f: f.write(json.dumps(done[-1]) + "\n")
(d / "summary.json").write_text(json.dumps({"suite": suite, "task": int(task), "successes": sum(x["success"] for x in done), "n": len(done), "episodes": done}))
'''
FAKE_CLAUDE = r'''#!/usr/bin/python3
import json, os, sys, time
from pathlib import Path
cfg = Path(os.environ["CLAUDE_CONFIG_DIR"]); n_file = cfg / "turns"; n = int(n_file.read_text()) if n_file.exists() else 0
msg = sys.stdin.read(); n_file.write_text(str(n + 1))
with (cfg / "seen.jsonl").open("a") as f: f.write(json.dumps({"msg": msg, "argv": sys.argv[1:], "ls": sorted(os.listdir(".")), "home": sorted(os.listdir("/home")), "env": sorted(os.environ), "net": os.path.exists("/sys/class/net")}) + "\n")
say = lambda **k: print(json.dumps(k), flush=True)
def submit(text, note="note"):
    Path("submission").mkdir(exist_ok=True); Path("submission/program.py").write_text(text); Path("SUBMIT").write_text(note)
def end(text="ok", error=False): say(type="result", subtype="success", is_error=error, result=text); sys.exit(1 if error else 0)
say(type="system", subtype="init")
turns = SCRIPT
if msg.startswith("The task is over"):
    Path("lessons").mkdir(exist_ok=True); Path("lessons/LESSONS.md").write_text("lesson"); end()
exec(turns[min(n, len(turns) - 1)])
end()
'''


class Bench:
    def __init__(self, turns: list[str], minutes=1.0, zero=0.5):
        self.root = Path(tempfile.mkdtemp(prefix="abltest"))
        self.home = self.root / "userhome"
        (self.home / ".claude").mkdir(parents=True)
        (self.home / ".claude" / ".credentials.json").write_text("secret")
        (self.home / "private_file").write_text("must stay hidden")
        code = self.root / "code"
        shutil.copytree(CODE, code, ignore=shutil.ignore_patterns("library", "__pycache__", "tests", ".git"))
        (code / "scripts" / "evaluate.py").write_text(STUB_EVAL)
        cfg = json.loads((code / "scripts" / "config.json").read_text())
        cfg.update(agent_minutes=minutes, zero_shot_minutes=zero)
        (code / "scripts" / "config.json").write_text(json.dumps(cfg))
        self.code = code
        for d in ("sim", "libero", "hub", "venv/bin", "lib_empty", "lib_full/tools/language/assets"):
            (self.root / d).mkdir(parents=True)
        (self.root / "venv/bin/python").symlink_to("/usr/bin/python3")
        (self.root / "lib_full/README.md").write_text("read me: open the middle drawer now")
        (self.root / "lib_full/tools/language/assets/trained_instructions.json").write_text(json.dumps({"libero_10": ["a b"] * 3 + ["open the middle drawer"] + ["c d"] * 6}))
        claude = self.root / "claude.py"
        claude.write_text(FAKE_CLAUDE.replace("SCRIPT", repr(turns)))
        claude.chmod(0o755)
        self.env = os.environ | {"HOME": str(self.home), "ABL_HOME": str(self.root / "abl"), "ABL_VENV": str(self.root / "venv"), "ABL_SIM": str(self.root / "sim"),
                                 "ABL_HF_HUB": str(self.root / "hub"), "LIBERO_CONFIG_PATH": str(self.root / "libero"), "ABL_CLAUDE": str(claude), "ABL_TICK": "0.2"}

    def start(self, phase="ablation", arm="nolib", job_s=600, suite="libero_10_lan"):
        env = self.env | {"JOB_END": str(time.time() + job_s)}
        lib = self.root / ("lib_full" if arm == "lib" else "lib_empty")
        self.dir = self.root / "abl" / "runs" / "t" / f"{phase}__{suite}__3__{arm}"
        self.phase, self.arm = phase, arm
        return subprocess.Popen([sys.executable, str(self.code / "scripts/session.py"), "--run", "t", "--phase", phase, "--arm", arm, "--suite", suite, "--task", "3",
                                 "--library", str(lib), "--frozen", "0/10"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, **k):
        p = self.start(**k)
        self.out = p.communicate(timeout=240)[0]
        return p.returncode

    state = property(lambda s: json.loads((s.dir / "state.json").read_text()))
    results = property(lambda s: json.loads((s.dir / "results.json").read_text()))
    seen = property(lambda s: [json.loads(x) for x in (s.dir / "claude" / "seen.jsonl").read_text().splitlines()])


class Tests(unittest.TestCase):
    def test_ablation_all_fixes_best_program(self):
        b = Bench([f"submit('SCORE={s}')" for s in (1, 4, 2, 6, 6, 3)])
        self.assertEqual(b.run(), 0, b.out if hasattr(b, "out") else "")
        s, c = b.state, b.results["checkpoints"]
        self.assertEqual([x["practice"] for x in s["attempts"]], ["1/10", "4/10", "2/10", "6/10", "6/10", "3/10"])
        self.assertEqual({k: v["program"] for k, v in c.items()}, {"0": 0, "1": 1, "3": 3, "5": 3})      # the tie goes to the earlier program
        self.assertEqual(s["stop_reason"], "all fixes used")
        t = [v["training_s"] for v in c.values()]
        self.assertEqual(t, sorted(t))
        self.assertGreaterEqual(c["5"]["training_s"], c["5"]["program_ready_s"])

    def test_stop_when_good_enough_and_reuse(self):
        b = Bench(["submit('SCORE=3')", "submit('SCORE=9')", "submit('SCORE=10')"])
        self.assertEqual(b.run(phase="heldout"), 0)
        self.assertEqual(len(b.state["attempts"]), 2)
        c = b.results["checkpoints"]
        self.assertEqual({k: v["program"] for k, v in c.items()}, {"0": 0, "1": 1, "3": 1})
        self.assertTrue(c["3"]["reused"])

    def test_heldout_last_fix_is_not_scored(self):
        b = Bench(["submit('SCORE=1')", "submit('SCORE=2')", "submit('SCORE=3')", "submit('SCORE=10')"])
        self.assertEqual(b.run(phase="heldout"), 0)
        a = b.state["attempts"]
        self.assertEqual([x["practice"] for x in a], ["1/10", "2/10", "3/10", None])
        self.assertEqual(b.results["checkpoints"]["3"]["program"], 3)
        self.assertNotIn("10/10", json.dumps(b.seen))

    def test_crash_uses_no_fix(self):
        b = Bench(["submit('CRASH')", "submit('SCORE=2')", "submit('CRASH')", "submit('SCORE=9')"])
        self.assertEqual(b.run(), 0)
        self.assertEqual([x["n"] for x in b.state["attempts"]], [0, 1])
        self.assertEqual(b.state["crashes"], 2)
        self.assertIn("Boom", b.seen[1]["msg"])

    def test_zero_shot_deadline_takes_draft(self):
        b = Bench(["Path('submission/program.py').write_text('SCORE=5'); time.sleep(60)", "submit('SCORE=9')"], minutes=0.5, zero=0.05)
        self.assertEqual(b.run(phase="heldout"), 0)
        a = b.state["attempts"]
        self.assertTrue(a[0]["draft"] and a[0]["program"])
        self.assertAlmostEqual(a[0]["submitted_agent_s"], 3.0, delta=0.3)
        self.assertEqual(a[1]["practice"], "9/10")

    def test_zero_shot_deadline_without_or_with_broken_draft(self):
        for first in ("time.sleep(60)", "Path('submission/program.py').write_text('CRASH'); time.sleep(60)"):
            b = Bench([first, "submit('SCORE=9')"], minutes=0.5, zero=0.05)
            self.assertEqual(b.run(phase="heldout"), 0)
            c = b.results["checkpoints"]
            self.assertEqual({k: v["program"] for k, v in c.items()}, {"0": None, "1": 1, "3": 1})
            self.assertIn("frozen policy", b.seen[1]["msg"])

    def test_time_used_up(self):
        b = Bench(["submit('SCORE=2')", "Path('submission/program.py').write_text('SCORE=10'); time.sleep(60)"], minutes=0.1)
        self.assertEqual(b.run(), 0)
        s = b.state
        self.assertEqual((s["stop_reason"], len(s["attempts"])), ("time used up", 1))
        self.assertAlmostEqual(s["agent_s"], 6.0, delta=0.05)
        self.assertEqual((b.dir / "attempts/0/submission/program.py").read_text(), "SCORE=2")

    def test_nothing_submitted(self):
        b = Bench(["time.sleep(60)"], minutes=0.05)
        self.assertEqual(b.run(), 0)
        self.assertEqual({v["program"] for v in b.results["checkpoints"].values()}, {None})

    def test_practice_does_not_use_agent_time(self):
        b = Bench(["submit('SCORE=1 SLOW')", "submit('SCORE=9')"])
        self.assertEqual(b.run(), 0)
        s = b.state
        self.assertGreater(s["attempts"][0]["practice_s"], 5)
        self.assertLess(s["agent_s"], 3)

    def test_job_killed_in_practice_and_in_a_turn(self):
        b = Bench(["submit('SCORE=1 SLOW')", "Path('half.txt').write_text('x'); time.sleep(60)", "submit('SCORE=9')"], minutes=2)
        p = b.start()
        while not list(b.root.glob("abl/runs/t/*/attempts/0/practice/*/episodes.jsonl")):
            time.sleep(0.1)
        time.sleep(1.5)
        p.send_signal(signal.SIGTERM)
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, 75)
        kept = len(next(b.root.glob("abl/runs/t/*/attempts/0/practice/*/episodes.jsonl")).read_text().splitlines())
        self.assertGreater(kept, 0)
        self.assertFalse((b.dir / "claude/.credentials.json").exists())
        p = b.start()                                                        # hard kill inside the second turn
        while not (b.dir / "work/half.txt").exists():
            time.sleep(0.1)
        time.sleep(1)
        p.kill()
        p.communicate()
        used = b.state["agent_s"]
        self.assertGreater(used, 0.5)
        self.assertEqual(b.run(), 0)
        self.assertGreater(b.state["agent_s"], used)
        self.assertEqual([x["practice"] for x in b.state["attempts"]], ["1/10", "9/10"])
        self.assertIn("interrupted", b.seen[-1]["msg"])
        self.assertIn("RESULT of program 0", b.seen[-1]["msg"])               # the last message is repeated
        self.assertEqual(len({x["argv"][x["argv"].index(k) + 1] for x in b.seen for k in ("--resume", "--session-id") if k in x["argv"]}), 1)

    def test_usage_limit_pauses_the_clock(self):
        b = Bench(["end('You have hit your usage limit', True)", "submit('SCORE=9')"])
        p = b.start(job_s=126)                                                # the job ends while waiting
        self.assertIn("waiting 600 s", p.communicate(timeout=120)[0])
        self.assertEqual(p.returncode, 75)
        self.assertLess(b.state["agent_s"], 3)
        self.assertEqual(b.run(), 0)
        self.assertIn("You are a research agent", b.seen[-1]["msg"])          # the task text reaches the agent again

    def test_library_arm(self):
        b = Bench(["Path('library/tools/language/assets/cache.json').write_text('{}'); submit('SCORE=9')"])
        self.assertEqual(b.run(arm="lib"), 0)
        self.assertTrue((b.dir / "lessons/LESSONS.md").exists())
        self.assertIn("LIBRARY.", b.seen[0]["msg"])
        self.assertNotIn("open the middle drawer", (b.dir / "work/library/README.md").read_text())
        self.assertIn("open the middle drawer", (b.root / "lib_full/README.md").read_text())        # the original is untouched
        self.assertFalse((b.root / "lib_full/tools/language/assets/cache.json").exists())
        lib = b.state["attempts"][0]["library"]
        self.assertTrue((b.dir / "libraries" / lib / "tools/language/assets/cache.json").exists())  # the evaluated library has the cache

    def test_isolation_and_pack(self):
        b = Bench(["submit('SCORE=9')"])
        self.assertEqual(b.run(), 0)
        x = b.seen[0]
        self.assertEqual(x["home"], ["agent"])
        self.assertNotIn("LIBRARY.", x["msg"])
        self.assertNotIn("ANTHROPIC_API_KEY", x["env"])
        self.assertEqual(x["ls"], ["TIME_LEFT", "examples", "harness", "library", "practice", "start", "submission"])
        for word in ("arm", "ablation", "held-out", "nolib", "experiment"):
            self.assertNotRegex(x["msg"].lower(), rf"\b{word}\b")
        with tarfile.open(b.root / f"abl/packed/t/{b.dir.name}.tgz") as t:
            names = t.getnames()
        self.assertFalse([n for n in names if "credentials" in n])
        self.assertTrue([n for n in names if n.endswith("events.jsonl")])
        self.assertEqual((b.home / ".claude/.credentials.json").read_text(), "secret")


if __name__ == "__main__":
    unittest.main(verbosity=2)

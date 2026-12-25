"""Tests of the evaluator (with a stub harness) and of the scripts around the sessions. Needs numpy, pillow, matplotlib; no GPU.
  ABL_BWRAP=<bwrap> python tests/test_pipeline.py"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_session import CODE, Bench  # noqa: E402

FAKE = {
    "torch.py": "import numpy as np\ndef manual_seed(s): open('/tmp/seeds' if False else __import__('os').environ['SEEDS'], 'a').write(f'{s}\\n')\ndef allclose(a, b): return np.allclose(a, b)\n",
    "harness/__init__.py": "",
    "harness/hooks.py": "class Steering:\n    def __init__(s, p): pass\n",
    "harness/introspect.py": "class Introspect:\n    def __init__(s, p, directions=None): pass\n",
    "harness/library.py": """
import importlib.util, numpy as np
W = [1.0]
def load_direction(n): raise KeyError(n)
def weights_fingerprint(p): return np.array(p.w)
def load_program(path):
    spec = importlib.util.spec_from_file_location('prog', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
class Context:
    def __init__(s, task, policy, st, intro): s.t = 0; s.instruction = task.instruction; s.policy = policy
    def close(s): pass
""",
    "harness/rollout.py": """
import numpy as np, time
from types import SimpleNamespace as N
DUMMY_ACTION = [0]
IMG = np.zeros((256, 256, 3), np.uint8)
OBS = {'agentview_image': IMG, 'robot0_eye_in_hand_image': IMG, 'robot0_eef_pos': np.zeros(3), 'robot0_eef_quat': np.zeros(4), 'robot0_gripper_qpos': np.zeros(2)}
def parse_episodes(s): a, _, b = s.partition('-'); return list(range(int(a), int(b or a) + 1))
def load_task(s, i): return N(suite=s, task_id=i, instruction='do it', init_states=[0] * 50)
class Env:
    def seed(s, e): pass
    def reset(s): return OBS
    def set_init_state(s, x): return OBS
    def step(s, a): return OBS, 0, False, {}
    def close(s): pass
def make_env(t): return Env()
class Policy:
    def __init__(s, n_action_steps=None): s.policy = N(w=[1.0]); s.n = n_action_steps
def run_episode(env, policy, task, e, on_step=None, program=None, steering=None, introspect=None, trace=False, ctx=None, save_obs=False):
    ctx.t = 7
    if on_step: on_step(1, OBS, np.zeros(7))
    r = {'episode': e, 'success': e % 2 == 0, 'steps': 7, 'seconds': 0.1}
    if trace: r['trace'] = {}
    if save_obs: r['obs'] = {'t': np.array([1])}
    return r
""",
}


class Evaluator(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="ableval"))
        for name, text in FAKE.items():
            (self.root / name).parent.mkdir(exist_ok=True, parents=True)
            (self.root / name).write_text(text)

    def go(self, program=None, *extra, episodes="0-3"):
        out = self.root / "out"
        args = [sys.executable, str(CODE / "scripts/evaluate.py"), "--root", str(self.root), "--tasks", "s:1", "--episodes", episodes, "--out", str(out), *extra]
        if program is not None:
            (self.root / "program.py").write_text(program)
            args += ["--program", str(self.root / "program.py")]
        p = subprocess.run(args, capture_output=True, text=True, env=os.environ | {"SEEDS": str(self.root / "seeds"), "PYTHONPATH": str(self.root)})
        f = out / "s__1" / "summary.json"
        return p.returncode, json.loads(f.read_text()) if f.exists() else None, p.stderr

    def test_frozen_and_seeds(self):
        code, s, err = self.go()
        self.assertEqual((code, s["successes"], s["n"]), (0, 2, 4), err)
        self.assertEqual((self.root / "seeds").read_text().split(), ["0", "1", "2", "3"])

    def test_start(self):
        code, _, err = self.go(None, "--start-only")
        self.assertEqual(code, 0, err)
        self.assertEqual({p.name for p in (self.root / "out").iterdir()}, {"start.npz", "task.json", "agentview.png", "wrist.png"})

    def test_crash_at_load_and_in_first_episode(self):
        for text in ("raise ValueError('x')\n", "import sys\nsys.exit(0)\n", "def setup(ctx):\n    1 / 0\n"):
            shutil.rmtree(self.root / "out", ignore_errors=True)
            code, s, err = self.go(text, "--stop-on-crash")
            self.assertEqual((code, s), (3, None), err)
            self.assertTrue((self.root / "out/crash.json").exists())

    def test_later_crash_is_a_failed_episode(self):
        code, s, err = self.go("def setup(ctx):\n    import torch\n    n = open(__import__('os').environ['SEEDS']).read().split()[-1]\n    assert n != '2'\n", "--stop-on-crash", "--save")
        self.assertEqual((code, s["successes"]), (0, 1), err)
        self.assertIn("error", s["episodes"][2])

    def test_crashing_program_in_the_heldout_test_scores_zero(self):
        for text in ("raise ValueError('x')\n", "def setup(ctx):\n    1 / 0\n"):
            shutil.rmtree(self.root / "out", ignore_errors=True)
            code, s, err = self.go(text)
            self.assertEqual((code, s["successes"], s["n"]), (0, 0, 4), err)

    def test_changed_weights_and_timeout(self):
        code, s, err = self.go("def on_step(t, obs, a, ctx):\n    ctx.policy.policy.w = [2.0]\n")
        self.assertEqual((code, s["successes"]), (0, 0), err)
        shutil.rmtree(self.root / "out")
        code, s, err = self.go("import time\ndef setup(ctx):\n    try:\n        time.sleep(9)\n    except Exception:\n        pass\n", "--episode-timeout", "1", episodes="0")
        self.assertEqual((code, s["successes"]), (0, 0), err)
        self.assertIn("time limit", s["episodes"][0]["error"])

    def test_resume_after_a_cut_line(self):
        self.go(episodes="0-1")
        log = self.root / "out/s__1/episodes.jsonl"
        log.write_text(log.read_text() + '{"episode": 2, "succ')
        code, s, err = self.go()
        self.assertEqual((code, [e["episode"] for e in s["episodes"]]), (0, [0, 1, 2, 3]), err)
        self.assertEqual((self.root / "seeds").read_text().split(), ["0", "1", "2", "3"])


class Pipeline(unittest.TestCase):
    def test_whole_run(self):
        turn = ("if 'You maintain a library' in msg:\n    assert sorted(os.listdir('new_lessons')) == sorted(d for d in os.listdir('new_lessons')); "
                "Path('library/README.md').write_text(Path('library/README.md').read_text() + 'MERGED'); end()\n"
                "submit('SCORE=' + str(3 + 5 * ('LIBRARY.' in msg or n > 0)))")
        b = Bench([turn] * 8)
        abl, env = b.root / "abl", b.env | {"JOB_END": str(time.time() + 3000)}
        call = lambda name, *args: subprocess.run([sys.executable, str(b.code / "scripts" / name), *args], env=env, capture_output=True, text=True)
        good = {1, 2, 3, 5, 6, 9}
        for suite in ("libero_10", "libero_10_lan", "libero_10_swap", "libero_10_object"):
            for i in range(10):
                d = abl / "baselines" / f"{suite}__{i}"
                d.mkdir(parents=True)
                k = (8 if i in good else 0) if suite == "libero_10" else 1
                (d / "summary.json").write_text(json.dumps({"suite": suite, "task": i, "instruction": f"trained {i}", "successes": k, "n": 10}))
        r = call("pick_tasks.py", "--write")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        chosen = json.loads((abl / "tasks.json").read_text())["tasks"]
        self.assertEqual(len({t["task"] for t in chosen}), 6)
        self.assertFalse([t for t in chosen if t["suite"] == "libero_10_lan" and t["task"] in (1, 6)])
        self.assertEqual([t["phase"] for t in chosen], ["ablation"] * 3 + ["heldout"] * 3)
        self.assertEqual(call("pick_tasks.py", "--write").returncode, 1)                 # never overwritten
        self.assertNotEqual(call("heldout.py", "--run", "main").returncode, 0)            # too early
        self.assertNotEqual(call("merge.py", "--run", "main", "--library", str(b.root / "lib_full")).returncode, 0)
        order = []
        for _ in range(30):
            out = call("plan.py", "--run", "main").stdout
            nxt = out.strip().splitlines()[-1].removeprefix("next: ")
            order.append(nxt)
            if "04_merge" in nxt:
                r = call("merge.py", "--run", "main", "--library", str(b.root / "lib_full"))
            elif "05_heldout" in nxt:
                r = call("heldout.py", "--run", "main")
            elif "03_session" in nxt:
                v = dict(x.split("=", 1) for x in nxt.split() if "=" in x)
                lib = b.root / "lib_empty" if v["ARM"] == "nolib" else (abl / "runs/main/library_merged" if v["PHASE"] == "heldout" else b.root / "lib_full")
                r = call("session.py", "--run", "main", "--phase", v["PHASE"], "--arm", v["ARM"], "--suite", v["SUITE"], "--task", v["TASK"], "--library", str(lib), "--frozen", v["FROZEN"])
            else:
                break
            self.assertEqual(r.returncode, 0, nxt + "\n" + r.stdout + r.stderr)
        self.assertEqual(len(order), 15)                                                  # 12 sessions, merge, held-out, end
        arms = [x.split("ARM=")[1].split()[0] for x in order if "ARM=" in x]
        self.assertEqual(arms, ["lib", "nolib", "nolib", "lib"] * 3)
        self.assertIn("04_merge", order[6])
        self.assertIn("MERGED", (abl / "runs/main/library_merged/README.md").read_text())
        for t in chosen:
            if t["phase"] == "heldout":
                lib = abl / "runs/main" / f"heldout__{t['suite']}__{t['task']}__lib/library_start/README.md"
                self.assertIn("MERGED", lib.read_text())
                self.assertFalse(list((abl / "runs/main" / f"heldout__{t['suite']}__{t['task']}__nolib/library_start").iterdir()))
        r = call("report.py", "--run", "main")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rep = abl / "report/main"
        self.assertEqual({p.name for p in rep.iterdir()}, {"report.md", "results.csv", "success_time.png", "success_fixes.png"})
        self.assertNotIn("not tested", (rep / "report.md").read_text())
        r = call("audit.py", "--run", "main")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 kinds of hits", r.stdout)
        self.keep = b
        print((rep / "report.md").read_text(), rep)


if __name__ == "__main__":
    unittest.main(verbosity=2)

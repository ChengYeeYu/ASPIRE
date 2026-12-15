#!/usr/bin/env python3
"""Meta-learning inner loop: adapt the frozen VLA to a NEW task with a fixed budget, then evaluate.

  .venv/bin/python scripts/pipeline/adapt.py --entry library/adapt.py --tag v1 --tasks libero_90:3 libero_goal_task:0 --demos 1
  .venv/bin/python scripts/pipeline/adapt.py --entry library/adapt.py --tag v1 --split meta_train --limit 10 --demos 1
  .venv/bin/python scripts/pipeline/adapt.py --entry demolora --tag demolora --split meta_test --demos 1 --operator   # operator only

The entry is a Python file defining `adapt(env) -> str` (the path of the program to evaluate), or a built-in baseline:
  frozen     no adaptation
  selfimit   frozen rollouts on the budget -> LoRA on its own successes (no steering)
  demolora   LoRA on the task's demonstrations (env.demos), the standard one-shot fine-tuning baseline (no episodes used)
The entry sees only:
  env.instruction            the task's instruction (no suite, task id or task name)
  env.demos                  paths of replayed demonstrations of this task (same format as --save-obs episodes; [] when the task
                             has none, e.g. *_task suites); --demos K limits them
  env.budget                 simulator episodes left (each episode on initial states 0-19 costs one)
  env.run(program, episodes, save_obs=False, trace=False) -> summary dict; env.last_dir = that run's folder. Adaptation runs
                             may use anything (rewrites, input edits, teachers) to GENERATE data.
  env.workdir, env.log(msg)
The adaptation runs in a child process killed after --minutes (a killed or failed adaptation scores as the frozen policy).

Evaluation: the returned program runs blind on initial states --eval (default 20-29 meta-train, 20-49 meta-test) against the
frozen VLA with the same replanning interval. With --internal (the session-6 rule) the evaluated program must act on weights
and activations only: the instruction, the images, the state and the actions reach the VLA unchanged (violations raise and
score 0). Results: outputs/adapt/<tag>/<suite>__<task>.json and a line in outputs/adapt/RESULTS.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
PY = str(HERE / ".venv" / "bin" / "python")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts" / "pipeline"))
from verify import frozen_program, replan_steps  # noqa: E402

OUT = HERE / "outputs" / "adapt"
DEMOS = HERE / "outputs" / "demos"
DEMOS_TEST = HERE / "outputs" / "demos_test"          # meta-test demonstrations: operator evaluation only
DEV = range(0, 20)
BUILTIN = ("frozen", "selfimit", "demolora", "demolora_b")
DAMAGE = [("libero_goal", 2), ("libero_spatial", 0), ("libero_object", 0), ("libero_10", 2)]   # trained tasks, damage check


class BudgetExceeded(RuntimeError):
    pass


class Env:
    def __init__(self, suite: str, task: int, instruction: str, budget: int, workdir: Path, demos: list[str]):
        self._suite, self._task = suite, task
        self.instruction, self.budget, self.workdir, self.demos = instruction, budget, workdir, demos
        self.last_dir: Path | None = None
        self._k = 0
        workdir.mkdir(parents=True, exist_ok=True)

    def log(self, msg) -> None:
        with (self.workdir / "log.txt").open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    def run(self, program: str, episodes, save_obs: bool = False, trace: bool = False) -> dict:
        eps = list(episodes)
        if any(e not in DEV for e in eps):
            raise ValueError("adaptation episodes must be initial states 0-19")
        if len(eps) > self.budget:
            raise BudgetExceeded(f"{len(eps)} episodes requested, {self.budget} left")
        self.budget -= len(eps)
        (self.workdir / "spent.txt").write_text(str(self.budget))
        self._k += 1
        out = self.workdir / f"run{self._k:02d}"
        cmd = [PY, "scripts/pipeline/run_program.py", "--program", str(program), "--suite", self._suite, "--task", str(self._task),
               "--episodes", ",".join(map(str, eps)), "--out", str(out), "--blind"]
        cmd += ["--save-obs"] if save_obs else []
        cmd += ["--trace"] if trace else []
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            self.log(f"run failed: {r.stderr[-400:]}")
            raise RuntimeError(r.stderr[-400:])
        self.last_dir = out
        res = json.loads((out / "summary.json").read_text())
        self.log(f"run{self._k:02d} {Path(str(program)).name} eps {eps}: success {res['success_rate']:.2f}; budget left {self.budget}")
        return res


def _train(env, files: list[str], extra: list[str] | None = None) -> str:
    """LoRA on the given successful episodes (fixed recipe unless `extra` sets --accum/--lr), returns the baseline program."""
    r = subprocess.run([PY, str(HERE / "scripts" / "pipeline" / "baselines" / "selfimit_train.py"), "--files", *files,
                        "--out", str(env.workdir / "adapter"), *(extra or [])], cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        env.log(f"training failed: {r.stderr[-300:]}")
        return "none"
    prog = env.workdir / "baseline_program.py"
    prog.write_text((HERE / "scripts" / "pipeline" / "baselines" / "selfimit_program.py").read_text()
                    .replace("ADAPTER_PATH", str(env.workdir / "adapter")))
    return str(prog)


def builtin(name: str):
    if name == "frozen":
        return lambda env: "none"
    if name == "selfimit":
        def selfimit(env):
            res = env.run("none", range(env.budget), save_obs=True)
            wins = [str(env.last_dir / f"episode_{e['episode']}.npz") for e in res["episodes"] if e["success"]]
            env.log(f"selfimit: {len(wins)} own successes")
            return _train(env, wins) if wins else "none"
        return selfimit
    if name == "demolora":
        def demolora(env):
            env.log(f"demolora: {len(env.demos)} demonstrations")
            return _train(env, env.demos) if env.demos else "none"
        return demolora
    if name == "demolora_b":
        def demolora_b(env):                        # same data, the better recipe found in session 6 (E110)
            env.log(f"demolora_b: {len(env.demos)} demonstrations, shuffled batch 4, lr 1e-3, cosine")
            return _train(env, env.demos, ["--accum", "4", "--lr", "1e-3"]) if env.demos else "none"
        return demolora_b
    raise SystemExit(f"unknown built-in entry {name}")


def load_entry(path: str):
    if path in BUILTIN:
        return builtin(path)
    spec = importlib.util.spec_from_file_location("adapt_entry", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.adapt


def demos_for(suite: str, task: int, k: int) -> list[str]:
    d = DEMOS / f"{suite}__{task}"
    if not d.exists():
        d = DEMOS_TEST / f"{suite}__{task}"
    if k <= 0 or not (d / "meta.json").exists():
        return []
    meta = json.loads((d / "meta.json").read_text())
    ok = [x["demo"] for x in meta["demos"] if x["success"]]
    return [str(d / f"demo_{i}.npz") for i in ok[:k]]


def child(a) -> None:
    """Runs one adaptation (in its own process group, so the parent can kill it with every simulator it started)."""
    from harness.rollout import load_task
    work = Path(a.workdir)
    env = Env(a.suite, a.task, load_task(a.suite, a.task).instruction, a.budget, work, demos_for(a.suite, a.task, a.demos))
    try:
        program, error = load_entry(a.entry)(env) or "none", None
    except Exception as e:
        program, error = "none", f"{type(e).__name__}: {e}"
        env.log(f"adaptation failed: {error}")
    (work / "result.json").write_text(json.dumps({"program": str(program), "error": error, "budget_left": env.budget}))


def heldout(program: str, suite: str, task: int, eval_eps: str, out: Path, internal: bool) -> tuple[dict, str | None]:
    f = out / "summary_heldout.json"
    if not f.exists():
        cmd = [PY, "scripts/pipeline/run_program.py", "--program", program, "--suite", suite, "--task", str(task),
               "--episodes", eval_eps, "--heldout", "--blind", "--out", str(out)] + (["--internal"] if internal else [])
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            err = r.stderr.strip().splitlines()[-1][:300] if r.stderr.strip() else "evaluation failed"
            return {"episodes": [{"success": False}] * len(parse(eval_eps))}, err
    return json.loads(f.read_text()), None


def parse(spec: str) -> list[int]:
    from harness.rollout import parse_episodes as episodes
    return episodes(spec)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True, help="adapt-module path, or frozen | selfimit | demolora")
    p.add_argument("--tag", required=True, help="name of this run (outputs/adapt/<tag>/)")
    p.add_argument("--tasks", nargs="*", default=[], help="suite:task pairs")
    p.add_argument("--split", choices=["meta_train", "meta_test"])
    p.add_argument("--limit", type=int, help="first n tasks of the split")
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--demos", type=int, default=0, help="demonstrations per task given to the entry (LIBERO-90 has 3)")
    p.add_argument("--minutes", type=float, default=15, help="wall-clock limit per adaptation (enforced)")
    p.add_argument("--internal", action="store_true", help="evaluate under the internal-only rule (session 6)")
    p.add_argument("--eval", help="held-out initial states (default 20-29 meta-train, 20-49 meta-test)")
    p.add_argument("--damage", action="store_true",
                   help="also run the adapted program on 4 trained tasks (their own instructions, states 20-24) vs frozen")
    p.add_argument("--operator", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--suite", help=argparse.SUPPRESS)
    p.add_argument("--task", type=int, help=argparse.SUPPRESS)
    p.add_argument("--workdir", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        return child(a)
    split = json.loads((HERE / "outputs" / "meta" / "split.json").read_text())
    test = {(t["suite"], t["task"]) for t in split["meta_test"]}
    todo = [(s, int(t)) for s, t in (x.split(":") for x in a.tasks)]
    if a.split:
        todo += [(t["suite"], t["task"]) for t in split[a.split]][: a.limit]
    if any(t in test for t in todo) and not a.operator:
        raise SystemExit("meta-test tasks are reserved for the operator's final evaluation")
    if a.entry not in BUILTIN and not Path(a.entry).exists():
        raise SystemExit(f"no entry {a.entry}")
    run_dir = OUT / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    for suite, task in todo:
        rec = run_dir / f"{suite}__{task}.json"
        if rec.exists():
            continue
        eval_eps = a.eval or ("20-49" if (suite, task) in test else "20-29")
        work = run_dir / f"{suite}__{task}"
        work.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        cmd = [PY, __file__, "--child", "--entry", a.entry, "--tag", a.tag, "--suite", suite, "--task", str(task),
               "--budget", str(a.budget), "--demos", str(a.demos), "--workdir", str(work)]
        proc = subprocess.Popen(cmd, cwd=HERE, start_new_session=True, stdout=subprocess.DEVNULL,
                                stderr=open(work / "child_stderr.txt", "w"))
        try:
            proc.wait(timeout=60 * a.minutes)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        res = json.loads((work / "result.json").read_text()) if (work / "result.json").exists() else \
            {"program": "none", "error": f"timeout after {a.minutes} min", "budget_left": None}
        left = res.get("budget_left")
        if left is None and (work / "spent.txt").exists():
            left = int((work / "spent.txt").read_text())
        spent = a.budget - (left if left is not None else a.budget)
        program, error = res["program"], res["error"]
        prog, eval_err = heldout(program, suite, task, eval_eps, work / "eval", a.internal)
        error = error or eval_err
        n = None if program == "none" else replan_steps(program, None)
        base_prog = frozen_program(n)
        base, _ = heldout(base_prog, suite, task, eval_eps,
                          OUT / "_frozen" / Path(base_prog).stem / f"{suite}__{task}__{eval_eps}", False)
        k_p = sum(e["success"] for e in prog["episodes"]); k_b = sum(e["success"] for e in base["episodes"])
        n_e = len(prog["episodes"])
        damage = None
        if a.damage and program != "none":
            d_prog = d_base = 0
            for ds, dt in DAMAGE:
                r_p, _ = heldout(program, ds, dt, "20-24", work / "damage" / f"{ds}__{dt}", a.internal)
                r_b, _ = heldout(base_prog, ds, dt, "20-24",
                                 OUT / "_frozen" / Path(base_prog).stem / f"{ds}__{dt}__20-24", False)
                d_prog += sum(e["success"] for e in r_p["episodes"]); d_base += sum(e["success"] for e in r_b["episodes"])
            damage = f"{d_base}->{d_prog}/{5 * len(DAMAGE)}"
        out = {"suite": suite, "task": task, "entry": a.entry, "program": program, "episodes_spent": spent,
               "damage_trained_tasks": damage,
               "demos": len(demos_for(suite, task, a.demos)), "internal": a.internal,
               "adapt_minutes": round((time.time() - t0) / 60, 1), "eval": eval_eps,
               "frozen": f"{k_b}/{n_e}", "adapted": f"{k_p}/{n_e}", "error": error}
        rec.write_text(json.dumps(out, indent=1) + "\n")
        line = (f"| {a.tag} | {suite} {task} | {spent} | {out['demos']} | {'yes' if a.internal else 'no'} | {k_b}/{n_e} | "
                f"{k_p}/{n_e} | {out['adapt_minutes']} | {error or ''}{(' damage ' + damage) if damage else ''} |")
        res_md = OUT / "RESULTS.md"
        header = "| tag | task | episodes | demos | internal | frozen | adapted | minutes | error |\n|---|---|---|---|---|---|---|---|---|\n"
        if not res_md.exists():
            res_md.write_text(header)
        elif "| demos |" not in res_md.read_text():
            res_md.write_text(res_md.read_text() + "\nSession 6 format (demos, internal-only rule):\n\n" + header)
        with res_md.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()

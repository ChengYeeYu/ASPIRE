#!/usr/bin/env python3
"""Run one locked program (or the frozen VLA) on fixed starting states. Runs inside the evaluation sandbox (sandbox.py).

  python evaluate.py --root <folder with harness/ and library/> --program <file|none> --tasks libero_10_lan:3 --episodes 0-9 --out <dir>

Writes <out>/<suite>__<task>/episodes.jsonl (one line per finished episode; a restarted run skips them), summary.json, and with
--save episode_<n>.json (trace) and episode_<n>.npz (observations and actions).
An episode where the program raises counts as a failure. With --stop-on-crash, a program that cannot be loaded, or that raises
before any episode has finished, writes crash.json and exits with code 3.
--start-only saves the first observation of the first episode (start.npz) and runs nothing.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import traceback
from pathlib import Path

CRASH = 3


class EpisodeTimeout(BaseException):
    """Not an Exception: a program's own `except Exception` must not swallow it."""


def on_alarm(signum, frame):
    raise EpisodeTimeout("episode time limit reached")


def read_lines(path: Path) -> list[dict]:
    """Finished episodes; a line cut by a killed job is dropped."""
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--program", default="none")
    p.add_argument("--tasks", nargs="+", required=True, help="suite:task")
    p.add_argument("--episodes", default="0-9")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", action="store_true")
    p.add_argument("--stop-on-crash", action="store_true")
    p.add_argument("--start-only", action="store_true")
    p.add_argument("--episode-timeout", type=int, default=900)
    a = p.parse_args()
    sys.path.insert(0, str(a.root))
    import numpy as np
    from harness.rollout import DUMMY_ACTION, load_task, make_env, parse_episodes

    episodes = parse_episodes(a.episodes)
    tasks = [(t.rsplit(":", 1)[0], int(t.rsplit(":", 1)[1])) for t in a.tasks]
    if a.start_only:
        for suite, i in tasks:
            task, e = load_task(suite, i), episodes[0]
            env = make_env(task)
            env.seed(e)
            obs = env.reset()
            if task.init_states is not None and len(task.init_states):
                obs = env.set_init_state(task.init_states[e % len(task.init_states)])
            for _ in range(10):
                obs, _, _, _ = env.step(DUMMY_ACTION)
            env.close()
            keys = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
            a.out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.out / "start.npz", success=False, instruction=task.instruction, t=np.array([1]),
                                actions=np.zeros((0, 7), np.float32), **{k: np.array(obs[k])[None] for k in keys})
            from PIL import Image
            for key, name in (("agentview_image", "agentview.png"), ("robot0_eye_in_hand_image", "wrist.png")):
                Image.fromarray(np.ascontiguousarray(obs[key][::-1, ::-1])).save(a.out / name)      # as the policy sees it
            (a.out / "task.json").write_text(json.dumps({"suite": suite, "task": i, "instruction": task.instruction}) + "\n")
        return 0

    import torch
    from harness.hooks import Steering
    from harness.introspect import Introspect
    from harness.library import Context, load_direction, load_program, weights_fingerprint
    from harness.rollout import Policy, run_episode

    def crash(where: str) -> int:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "crash.json").write_text(json.dumps({"where": where, "traceback": traceback.format_exc()[-6000:]}, indent=1) + "\n")
        return CRASH

    module, load_error = None, None
    if a.program != "none":
        sys.path.insert(0, str(Path(a.program).resolve().parent))        # helper modules next to the program
        signal.signal(signal.SIGALRM, on_alarm)
        signal.alarm(a.episode_timeout)
        try:
            module = load_program(a.program)
        except (Exception, SystemExit, EpisodeTimeout):
            if a.stop_on_crash:
                return crash("loading the program")
            load_error = traceback.format_exc()[-3000:]
        finally:
            signal.alarm(0)
    n_steps = getattr(module, "N_ACTION_STEPS", None)

    def build():
        policy = Policy(n_action_steps=n_steps)
        dirs = {}
        for d in getattr(module, "DIRECTIONS", []) if module else []:
            data = load_direction(d)
            for layer in range(data["unit"].shape[0]):
                dirs[f"{d}@{layer}"] = (data["where"], layer, data["unit"][layer])
        return policy, Steering(policy), Introspect(policy, directions=dirs), weights_fingerprint(policy.policy)

    try:
        built = build() if load_error is None else None
    except KeyError as err:                                              # a missing direction is the program's fault
        if a.stop_on_crash:
            return crash("setting up the program")
        raise err
    signal.signal(signal.SIGALRM, on_alarm)
    for suite, i in tasks:
        out = a.out / f"{suite}__{i}"
        out.mkdir(parents=True, exist_ok=True)
        log = out / "episodes.jsonl"
        done = {r["episode"]: r for r in read_lines(log)}
        log.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
        todo = [e for e in episodes if e not in done]
        task = load_task(suite, i)
        env = make_env(task) if todo and load_error is None else None
        for e in todo:
            if load_error is not None:
                r = {"episode": e, "success": False, "steps": 0, "seconds": 0.0, "error": load_error}
            else:
                r = one_episode(e, env, task, module, built, a, out, run_episode, Context, weights_fingerprint, torch, np)
                if r.pop("rebuild", False):
                    built = build()
                if "error" in r and a.stop_on_crash and not any("error" not in x for x in done.values()):
                    (a.out / "crash.json").write_text(json.dumps({"where": f"episode {e}", "traceback": r["error"]}, indent=1) + "\n")
                    return CRASH
            done[e] = r
            with log.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{suite} {i} episode {e}: {'success' if r['success'] else 'failure'} ({r['steps']} steps, {r['seconds']} s)", flush=True)
        if env is not None:
            env.close()
        runs = [done[e] for e in episodes]
        (out / "summary.json").write_text(json.dumps(
            {"suite": suite, "task": i, "instruction": task.instruction, "n_action_steps": n_steps, "successes": sum(r["success"] for r in runs),
             "n": len(runs), "episodes": runs}, indent=1) + "\n")
    return 0


def one_episode(e, env, task, module, built, a, out, run_episode, Context, fingerprint, torch, np) -> dict:
    policy, steering, intro, before = built
    ctx = Context(task, policy, steering, intro)
    call = (lambda name: getattr(module, name, None)) if module is not None else (lambda name: None)
    prog, step, setup, end = call("program"), call("on_step"), call("setup"), call("on_end")
    fn = (lambda t, obs, internals: prog(t, obs, internals, ctx)) if prog else None
    on_step = (lambda t, obs, action: step(t, obs, action, ctx)) if step else None
    torch.manual_seed(e)                                                 # same policy noise for every program on this state
    np.random.seed(e)
    t0, r, error = time.time(), None, None
    signal.alarm(a.episode_timeout)
    try:
        if setup:
            setup(ctx)
        r = run_episode(env, policy, task, e, on_step=on_step, program=fn, steering=steering if fn else None, introspect=intro,
                        trace=a.save, ctx=ctx, save_obs=a.save)
        if end:
            end(r, ctx)
    except (Exception, SystemExit, EpisodeTimeout):
        error = traceback.format_exc()[-3000:]
    finally:
        signal.alarm(0)
        ctx.close()
    changed = [x.shape for x in (fingerprint(policy.policy),) if x.shape != before.shape or not torch.allclose(x, before)]
    if error is None and changed:
        error = "the program left the VLA changed after the episode; undo in-place edits in on_end(result, ctx)"
    if error is not None:
        return {"episode": e, "success": False, "steps": ctx.t, "seconds": round(time.time() - t0, 1), "error": error,
                "rebuild": bool(changed) or r is None}
    if a.save:
        np.savez_compressed(out / f"episode_{e}.npz", success=r["success"], instruction=ctx.instruction, **r.pop("obs"))
        (out / f"episode_{e}.json").write_text(json.dumps(r, indent=1) + "\n")
    return {k: r[k] for k in ("episode", "success", "steps", "seconds")}


if __name__ == "__main__":
    sys.exit(main())

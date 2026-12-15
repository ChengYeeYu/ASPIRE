"""THE LIBRARY'S ADAPTATION PROCEDURE, v9 (session 7): v8 + ROUTING. Every final adapter is returned as a ROUTED program
(programs/templates/routed_adapter_program.py): attached only when the VLA's own instruction x scene key (tools/adapters/router.py,
VLM L2 language + agentview tokens of the first observation) matches the adapted task (s7_routed: one-demo LoRA 33/60 with damage
18.7/20 vs always-on 35/60 with damage 5.5/20). NO DEMONSTRATION (env.demos == []): the v4b teachers (retrieved trained skills,
sequences, counterfactual layouts, experience store) generate the first successes, which are distilled relabelled with the new
instruction (E96; one success is enough, E99) and routed. v8 and older: archived (see experiments/README.md).

v8 (session 6, internal-only): REPLAY -> COMPILE -> PRACTISE -> RECOMPILE.

v8 (E110): with more than one episode of data the baseline recipe (batch 1, fixed order, lr 1e-4, 300-400 steps) UNDERFITS
(~1.5 passes per chunk; corrective labels not learned at all): replays and practice successes are compiled with the shuffled,
batched recipe (wspace.fit_mt, effective batch 4, lr 1e-3, cosine; offline held-out error 0.296 vs 0.412). v7 archived.

v7 (E109): one demonstration replayed OPEN-LOOP from the task's other initial states succeeds most of the time (LIBERO's
initial-state variation is small: 9 7/8, 18 8/8, 36 2/8), so the adaptation first turns the demo into many successful
trajectories with real observations (adaptation-only data generator programs/templates/replay_program.py), then compiles demos +
replays into the adapter; practice/recompile as v6b. v6 below.

scripts/adapt.py calls adapt(env) once per NEW task and evaluates the returned program on unseen initial states against the
frozen VLA (with --internal: the program may change weights and activations only). env gives:
  env.instruction, env.demos (replayed demonstrations, [] for *_task suites), env.budget (episodes on initial states 0-19),
  env.run(program, episodes, save_obs=False) -> summary; env.last_dir; env.workdir; env.log(msg).   15 min wall clock.

Procedure (JOURNAL session 6):
 1. COMPILE the demonstration(s) into a LoRA adapter (library/tools/compile.py; recipe RECIPE).
 2. PRACTISE: run the adapted VLA on the first half of the budget (observations saved). Its own successes are close to its
    action distribution (session 3 E68: distillability depends on that), so they are the best extra data.
 3. RECOMPILE from scratch on demos + own successes; practise again on the second half; recompile on everything.
    If the compiled demo never succeeds, the frozen VLA practises instead (its successes, if any, are compiled with the demo).
 4. The program = frozen VLA + the last adapter (or "none" if nothing ever succeeded and there is no demo).
Without demonstrations the v4b retrieval procedure (tools/retrieval/skill_retrieval.py, formerly adapt_v4b.py) generates teacher successes; its distilled adapter
(relabelled with the new instruction, E96) is the internal program; its text-level plan is not used for evaluation.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

LIB = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(LIB))
PY = str(LIB.parent / ".venv" / "bin" / "python")
COMPILE = str(LIB / "tools" / "adapters" / "compile.py")
LIMIT_SEC = 14.0 * 60
RECIPE = {"rank": 8, "targets": "q_proj,v_proj", "steps": 300, "accum": 1}
ROUND = 6
REPLAY_EPS = 12
REPLAY_STEPS = 400
ROUND0 = 8
RECOMPILE_STEPS = 200
COMPILE_SEC = 100
RECIPE_MORE = {"rank": 8, "targets": "q_proj,v_proj", "steps": 200, "accum": 4, "lr": 1e-3}   # recompile from current
RECIPE_DATA = {"rank": 8, "targets": "q_proj,v_proj", "steps": 300, "accum": 4, "lr": 1e-3}   # v8: demos + replays


def _compile(env, files, name, recipe, init=None):
    out = env.workdir / name
    cmd = [PY, COMPILE, "--out", str(out), "--instr", env.instruction, "--rank", str(recipe["rank"]),
           "--targets", recipe["targets"], "--steps", str(recipe["steps"]), "--accum", str(recipe["accum"])]
    if init:
        cmd += ["--init", init]
    if recipe.get("lr"):
        cmd += ["--lr", str(recipe["lr"])]
    if recipe.get("which"):
        cmd += ["--which", recipe["which"]]
    r = subprocess.run(cmd + [str(f) for f in files], cwd=LIB.parent, capture_output=True, text=True)
    if r.returncode != 0:
        env.log(f"compile {name} failed: {r.stderr[-300:]}")
        return None
    return str(out) + "_program.py"


def _wins(env, res):
    return [env.last_dir / f"episode_{e['episode']}.npz" for e in res["episodes"] if e["success"]]


def _route(env, adapter_base: str, files=None) -> str:
    """Wrap a compiled adapter (path without extension) into a routed program; key from the first frame of `files` (or of any
    episode saved during adaptation)."""
    files = [str(f) for f in (files or [])] or sorted(str(f) for f in env.workdir.glob("**/episode_*.npz"))[:1]
    if not files:
        env.log("v9: no frame for the route key, adapter left always on")
        return None
    key = env.workdir / "route_key.pt"
    r = subprocess.run([PY, str(LIB / "tools" / "adapters" / "compile_route_key.py"), "--out", str(key), "--instr", env.instruction, files[0]],
                       cwd=LIB.parent, capture_output=True, text=True)
    if r.returncode != 0:
        env.log(f"v9: route key failed {r.stderr[-300:]}")
        return None
    env.log(f"v9: {r.stdout.strip()[-400:]}")
    prog = env.workdir / "routed_program.py"
    prog.write_text((LIB / "programs" / "templates" / "routed_adapter_program.py").read_text()
                    .replace("ADAPTER_PATH", str(Path(adapter_base).resolve())).replace("KEY_PATH", str(key.resolve())))
    return str(prog)


def _teacher(env):
    """No demonstration: the v4b text-level search (retrieved skills, sequences, counterfactual layouts) GENERATES successes;
    they are distilled RELABELLED with the new instruction (E96) and only that adapter is returned (internal-only)."""
    from tools.retrieval import skill_retrieval as v4b
    v4b.MIN_DISTIL = 1                                    # v9: one teacher success is enough to distil from (E99)
    v4b.LIMIT_SEC = 12.0 * 60                             # leave time for the route key
    n0 = len(v4b.EXPERIENCE.read_text().splitlines()) if v4b.EXPERIENCE.exists() else 0
    plan = v4b.adapt(env)
    env.log(f"v6: no demos, teacher plan {plan}")
    lines = v4b.EXPERIENCE.read_text().splitlines()[n0:] if v4b.EXPERIENCE.exists() else []
    rec = next((json.loads(x) for x in reversed(lines) if json.loads(x).get("instr") == env.instruction), None)
    if not rec or not rec.get("adapter"):
        return "none"
    src = Path(rec["adapter"]) if Path(rec["adapter"]).is_absolute() else LIB / rec["adapter"]
    meta = json.loads(src.with_suffix(".json").read_text())
    out = env.workdir / "teacher_adapter"
    (out.with_suffix(".pt")).write_bytes(src.with_suffix(".pt").read_bytes())
    out.with_suffix(".json").write_text(json.dumps({"cfg": {"rank": meta["rank"], "targets": meta["targets"],
                                                            "where": meta["where"], "which": None}, "from": str(src)}))
    tpl = (LIB / "programs" / "templates" / "adapter_program.py").read_text()
    prog = env.workdir / "teacher_adapter_program.py"
    prog.write_text(tpl.replace("ADAPTER_PATH", str(out.resolve())))
    env.log(f"v6: teacher distilled adapter {src.name} ({rec.get('successes')}/{rec.get('trials')} plan wins)")
    return _route(env, str(out)) or str(prog)


def adapt(env):
    t0 = time.time()
    left = lambda: LIMIT_SEC - (time.time() - t0)  # noqa: E731
    demos = list(env.demos)
    if not demos:
        return _teacher(env)
    # v7: replay the demonstrations from initial states 0..REPLAY_EPS-1 (cycling over demos) to multiply them
    rep_wins, nxt_ep = [], 0
    tpl = (LIB / "programs" / "templates" / "replay_program.py").read_text()
    n_rep = min(REPLAY_EPS, env.budget)
    for i, d in enumerate(demos):
        eps = list(range(i, n_rep, len(demos)))
        if not eps:
            continue
        rp = env.workdir / f"replay_{i}.py"
        rp.write_text(tpl.replace("DEMO_PATH", str(d)).replace("ADAPTER_PATH", "").replace("NOISE_STD", "0"))
        try:
            res = env.run(str(rp), eps, save_obs=True)
            rep_wins += _wins(env, res)
        except Exception as err:                          # noqa: BLE001
            env.log(f"v7: replay failed {err}")
    nxt_ep = n_rep
    env.log(f"v7: {len(rep_wins)}/{n_rep} replays succeeded ({time.time() - t0:.0f}s)")
    data = demos + rep_wins
    prog = _compile(env, data, "a0", RECIPE_DATA if rep_wins else RECIPE)
    if prog is None:
        return "none"
    demos = data
    # v6b: practise -> recompile FROM the current adapter on demos + own successes -> keep the new adapter only if its practice
    # rate is at least the current one's (posterior with a 1-pseudo-episode prior at 0.3). s6_v6 task 9: a from-scratch recompile
    # on demo + 1 success with another recipe went 0/14 while a0 was 5/10 held-out.
    tally = {prog: [0, 0]}
    post = lambda p: (tally[p][0] + 0.3) / (tally[p][1] + 1)  # noqa: E731
    wins, current, best, sec_ep, k = [], prog, prog, 40.0, 0
    while nxt_ep < 20 and env.budget > 0:
        n = min(ROUND if k else ROUND0, 20 - nxt_ep, env.budget)
        while n > 0 and left() < 25 + n * sec_ep + COMPILE_SEC + 20:
            n -= 1
        if n <= 0:
            break
        eps = list(range(nxt_ep, nxt_ep + n)); nxt_ep += n
        t1 = time.time()
        try:
            res = env.run(current, eps, save_obs=True)
        except Exception as err:                          # noqa: BLE001
            env.log(f"v6: practice failed {err}")
            break
        sec_ep = max(5.0, (time.time() - t1 - 20) / n)
        w = _wins(env, res); wins += w; k += 1
        tally[current][0] += len(w); tally[current][1] += n
        env.log(f"v6: practice {k} with {Path(current).name}: {len(w)}/{n} ({sec_ep:.0f} s/ep, {left():.0f}s left)")
        best = max(tally, key=post)
        if wins and nxt_ep < 20 and env.budget > 0 and left() > COMPILE_SEC + 30 + 6 * sec_ep:
            base = Path(best[: -len("_program.py")])
            nxt = _compile(env, demos + wins, f"a{k}", RECIPE_MORE, init=str(base) + ".pt")
            if nxt:
                tally[nxt] = [0, 0]; current = nxt
        else:
            current = best
    best = max([p for p in tally if tally[p][1]] or [prog], key=post)
    env.log(f"v6: tally {json.dumps({Path(p).name: t for p, t in tally.items()})} -> {Path(best).name}")
    current = best
    (env.workdir / "v6.json").write_text(json.dumps({"program": current, "wins": [str(w) for w in wins]}))
    routed = _route(env, current[: -len("_program.py")], files=[demos[0]] if demos else None) if left() > 75 else None
    return routed or current

"""THE LIBRARY'S ADAPTATION PROCEDURE (meta-learning inner loop), v4b (session 5): RETRIEVE -> SCREEN -> DISTIL -> STORE.

scripts/pipeline/adapt.py calls adapt(env) once per NEW task and evaluates the program it returns on unseen initial states, against the
frozen VLA. env gives only:
  env.instruction            the instruction (no suite, task id or name; programs also run blind: ctx.task.suite == "unknown")
  env.budget                 simulator episodes left (initial states 0-19; default budget 20)
  env.run(program, episodes, save_obs=False, trace=False) -> summary dict ({"episodes": [{"episode", "success", ...}], ...});
                             env.last_dir is that run's folder (episode_<n>.npz observations with --save-obs, traces)
  env.workdir                a private folder for this task (adapters, edits, generated programs)
  env.log(msg)
Offline work (lab, LoRA training, closed-form edits) costs no episodes but counts against the wall-clock limit (15 min).
Return the path of a program file (it may load anything written to env.workdir or stored in the library), or "none".

Procedure (JOURNAL session 5, E90-E101; held-out results in experiments/2026-11-08_s5_meta-learning/README.md):
 1. Episode 0 runs the normalised instruction (observations saved) -> scene key of the first frame (tools/retrieval/skills.py).
 2. Candidates (tools/retrieval/skills.candidates): trained skills of the same scene ranked by how much of the new goal they contain
    (a trained composite whose execution passes through the new goal state succeeds as soon as that state occurs, E91), pairs
    of in-scene skills run in sequence (tools/retrieval/seqprog), the EXPERIENCE STORE (tasks adapted before: their winning plans and
    their LEARNED ADAPTERS, retrieved by scene key + instruction overlap), and the instruction itself.
 3. Successive halving with multiplexed runs (one simulator process screens several candidates): 5 x 2, then 2 x 3 episodes;
    round 1 always includes the instruction itself and its dialect-pruned form (skills.prune_oov) (v3); in scenes with several
    recorded trained layouts the 6 best COUNTERFACTUAL LAYOUTS (a layout's wording + its frames for the first 6 chunks, E101)
    are arms, 2 episodes each, then the best 2 for 2 more (v4b; v4's 1 episode per arm missed the right layout).
 4. The rest of the budget goes to the best plan. The PROGRAM is that plan.
    DISTIL (E96): if it succeeded >= MIN_DISTIL times, its successes -> LoRA adapter RELABELLED with the new instruction
    (library/tools/distil.py, ~1 min): a learned skill (the VLA executes the NEW instruction itself), stored for later tasks
    (retrieved as a candidate when a related instruction arrives in the same scene; pooled library adapters).
 5. STORE: the result, plan and adapter go to library/skills/experience.jsonl and library/adapters/learned/, so later tasks in the
    same scene can retrieve them (the library grows with every adapted task).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LIB))
from tools.retrieval import seqprog, skills  # noqa: E402

EXPERIENCE = LIB / "tools" / "retrieval" / "assets" / "experience.jsonl"
LEARNED = LIB / "tools" / "adapters" / "assets" / "learned"
PY = str(LIB.parent / ".venv" / "bin" / "python")
STORE = True              # append results to the experience store (scripts/pipeline/adapt.py runs on meta-train)
DISTIL = True
SEC_PER_EP = 30           # failing 400-step episode with 10-step replanning ~25 s; +20 s per simulator process
LIMIT_SEC = 13.5 * 60     # scripts/pipeline/adapt.py stops adaptation runs after 15 min
DISTIL_SEC = 100
PRIOR_N = 2.0
MIN_DISTIL = 5            # successes needed to store a learned skill


def _load_experience(instr=None, key=None):
    """Stored results with at least one success; the same task (identical instruction and scene) is left out, so a re-run of a
    task measures transfer from OTHER tasks only."""
    out = []
    if EXPERIENCE.exists():
        for line in EXPERIENCE.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if e.get("successes", 0) > 0:
                    e["key"] = np.asarray(e["key"], dtype=np.float32)
                    for f in ("adapter", "plan_adapter"):          # stored relative to library/ (portable copies)
                        if e.get(f) and not Path(e[f]).is_absolute():
                            e[f] = str(LIB / e[f])
                        if e.get(f) and not Path(e[f]).with_suffix(".pt").exists():
                            e[f] = None
                    if instr is not None and key is not None and e["instr"] == instr and float(e["key"] @ key) > 0.97:
                        continue
                    out.append(e)
    return out


def _first_key(run_dir: Path, ep: int):
    f = run_dir / f"episode_{ep}.npz"
    if not f.exists():
        return None
    return skills.scene_key(np.load(f)["agentview_image"][0])


def _safe_run(env, prog, eps, t0, save_obs=True, reserve=0):
    """env.run unless it would overrun the wall clock (then fewer episodes, or None)."""
    left = LIMIT_SEC - reserve - (time.time() - t0) - 20
    n = min(len(eps), int(left // SEC_PER_EP))
    if n < 1:
        env.log("skipping run: wall clock")
        return None
    try:
        return env.run(prog, eps[:n], save_obs=save_obs)
    except (TimeoutError, RuntimeError) as err:
        env.log(f"run failed: {err}")
        return None


def _pk(plan, ad=None):
    return json.dumps([plan, ad])


def adapt(env):
    t0 = time.time()
    instr = env.instruction
    index = skills.SkillIndex()
    work = Path(env.workdir)
    tally, wins = {}, {}                                   # plan key -> [successes, trials]; plan key -> success npz files

    def run(name, arms, eps, reserve=0):
        """arms: list of (plan, adapter or None); episode i of the run -> arm i mod len(arms)."""
        plans, ads = [a[0] for a in arms], [a[1] for a in arms]
        prog = seqprog.write_mux(work / f"{name}.py", plans, ads if any(ads) else None)
        res = _safe_run(env, prog, eps, t0, reserve=reserve)
        if res is None:
            return None
        for i, e in enumerate(res["episodes"]):
            k = _pk(*arms[i % len(arms)])
            t = tally.setdefault(k, [0, 0])
            t[0] += int(e["success"]); t[1] += 1
            if e["success"]:
                wins.setdefault(k, []).append(str(env.last_dir / f"episode_{e['episode']}.npz"))
        return res

    def rate(k):
        s, n = tally.get(k, [0, 0])
        return s / max(n, 1)

    def post(k):
        """Posterior mean with PRIOR_N pseudo-episodes at the retrieval score (s5_v2 72: a 3/4 streak of the bare instruction
        beat the superset composite, which was 16/20 elsewhere; held-out 1/10)."""
        s, n = tally.get(k, [0, 0])
        p = min(max(prior.get(k, 0.0), 0.0), 1.0)
        return (s + PRIOR_N * p) / (n + PRIOR_N)

    # 1. one episode of the instruction itself -> scene key
    orig = [skills.normalise(instr)]
    res = run("screen0", [(orig, None)], [0])
    key = _first_key(env.last_dir, 0) if res is not None else None
    cands = skills.candidates(instr, key, index, k=5, extra=_load_experience(instr, key))
    prior = {}
    for c in cands:
        ad = (c.get("adapters") or [None])[0]
        prior[_pk(c["plan"], ad)] = c["score"]
        env.log(f"cand {c['score']:.2f} {c['plan']} ad={ad} ({c['why']})")
    if key is not None:
        sims = index.scene_sim(key)
        env.log(f"scene: nearest trained {index.name[int(np.argmax(sims))]} sim {sims.max():.2f}")

    # 2. successive halving: 5 x 2, then 2 x 3. Round 1 always keeps the instruction itself (and its dialect-pruned form):
    # with 10-step replanning the frozen VLA sometimes succeeds alone, and one success is enough to distil from (E99).
    top = [(c["plan"], (c.get("adapters") or [None])[0]) for c in cands if c["plan"] != orig or (c.get("adapters") or [None])[0]]
    pruned = [skills.prune_oov(instr, index)]
    own = [(orig, None)] + ([(pruned, None)] if pruned != orig else [])
    arms = top[:5 - len(own)] + own
    # v4: in multi-layout scenes with recorded layouts, every COUNTERFACTUAL LAYOUT is an arm (E101), 1 episode each first
    cfc = skills.cf_candidates(instr, key, index)
    for c in cfc:
        prior[_pk(c["plan"], None)] = c["score"]
        env.log(f"cand {c['score']:.2f} cf {c['plan'][0]['cf']} ({c['why']})")
    if cfc:      # v4b: 2 episodes each for the best text arm + the 6 best layouts (1 episode per arm was fooled by one hard
        arms = arms[:1] + [(c["plan"], None) for c in cfc][:6]    # initial state: spatial_task 0, layout 1 is 9/10 on eps 0-9)
    per1 = 2
    next_ep = 1
    for r, (n, per) in enumerate([(len(arms), per1), (2, 2 if cfc else 3)]):
        arms = arms[:n]
        eps = list(range(next_ep, min(next_ep + len(arms) * per, 20)))
        if not eps or len(eps) > env.budget or run(f"screen{r + 1}", arms, eps, reserve=DISTIL_SEC) is None:
            break
        next_ep = eps[-1] + 1
        order = sorted(tally, key=lambda k: (-post(k), -tally[k][0], -prior.get(k, 0)))
        arms = [tuple(json.loads(k)) for k in order]
        env.log(f"round {r + 1}: " + "; ".join(f"{k} {tally[k][0]}/{tally[k][1]}" for k in order))
    best_plan, best_ad = arms[0]
    bk = _pk(best_plan, best_ad)
    program, chosen = None, bk

    # 3. the rest of the budget on the best plan (more evidence + more successes), then DISTIL all its successes into an
    # adapter for the NEW instruction and store it as a learned skill (v3: the program stays the plan; E96/s5_v2 showed the
    # learned skill matches the plan only when distilled from >= ~5 successes; from 3-4 it can collapse: 72 0/3).
    if next_ep < 20 and env.budget > 0:
        run("screen_final", [(best_plan, best_ad)], list(range(next_ep, min(20, next_ep + env.budget))), reserve=DISTIL_SEC)
    files = wins.get(bk, [])
    adapter = None
    if DISTIL and len(files) >= MIN_DISTIL and time.time() - t0 < LIMIT_SEC - DISTIL_SEC:
        slug = hashlib.md5((instr + str(key.round(2).tolist() if key is not None else "")).encode()).hexdigest()[:10]
        out = LEARNED / f"{'_'.join(skills.words(instr))[:40]}_{slug}"
        try:
            LEARNED.mkdir(parents=True, exist_ok=True)
            r = subprocess.run([PY, str(LIB / "tools" / "adapters" / "distil.py"), "--out", str(out), "--instr", orig[0], *files],
                               cwd=LIB.parent, capture_output=True, text=True, timeout=DISTIL_SEC + 60)
            if r.returncode == 0:
                adapter = str(out)
                env.log(f"distilled {len(files)} successes -> {adapter}")
            else:
                env.log(f"distil failed: {r.stderr[-300:]}")
        except (OSError, subprocess.TimeoutExpired) as err:
            env.log(f"distil failed: {err}")
    s, n = tally.get(bk, [0, 0])
    env.log(f"best plan {best_plan} ad={best_ad}: {s}/{n}; chosen {chosen}; tally " + json.dumps(tally))
    if STORE and key is not None:
        try:
            with EXPERIENCE.open("a") as f:
                rel = lambda a: (str(Path(a).relative_to(LIB)) if a and Path(a).is_relative_to(LIB) else a)
                f.write(json.dumps({"instr": instr, "plan": best_plan, "plan_adapter": rel(best_ad), "successes": s, "trials": n,
                                    "adapter": rel(adapter), "learned": [len(files), 0] if adapter else None,
                                    "key": key.round(5).tolist(), "tally": tally, "wins": wins.get(bk, [])}) + "\n")
        except OSError as err:                              # read-only library copy (operator evaluation)
            env.log(f"experience store not written: {err}")
    plan, ad = json.loads(chosen)
    if tally.get(chosen, [0, 0])[0] == 0:
        return "none"
    return seqprog.write_program(work / "adapted.py", plan, adapters=ad, description=f"skill plan {plan} adapter {ad}")

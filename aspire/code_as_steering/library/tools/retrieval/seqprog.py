"""Skill-sequence programs (session 5): run the frozen VLA on a list of instructions (sub-skills) one after the other.

make(subs, adapters=None) -> dict of program hooks (setup / on_step / on_end) for a generated program file:
    from tools.retrieval import seqprog
    SUBS = ["turn on the stove and put the moka pot on it"]
    globals().update(seqprog.make(SUBS))
A sub-skill ends when the gripper releases an object it held for > HOLD steps (pick-and-place done), or when the hand has
stalled (< 1 cm in 30 steps after 40 steps; e.g. a drawer or knob skill finished). Proprioception only.
A step may also be a dict {"instr": str, "until": "auto" | "lift" | "grasp" | "never", "shift": [dx, dy, dz]}:
  until "lift": switch after the object has been held >= 8 steps and lifted 3 cm (phase-switched composition: pick with one
  skill's wording, carry/place with another's); "shift": the proprio eef position the VLA sees is offset by -shift, so its
  memorised motion lands shift metres away (E88: the near-term plan is anchored on proprioception); "cf": a trained task
  name (e.g. "libero_spatial__8") whose recorded agentview frames replace the real one for the first "cf_k" chunks of the step
  (counterfactual-scene reach, session 4 E84).
adapters: optional list (one per sub-skill, or one for all) of adapter paths (LoRA saved with harness.lora.save + .json meta);
the adapter of the active sub-skill is attached, the others are off.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HOLD = 15


def _step(x):
    if isinstance(x, str):
        return {"instr": x, "until": "auto", "shift": None, "assist": None, "cf": None, "cf_k": 6}
    return {"instr": x["instr"], "until": x.get("until", "auto"), "shift": x.get("shift"), "assist": x.get("assist"),
            "cf": x.get("cf"), "cf_k": int(x.get("cf_k", 6))}


_CF = {}


def _cf_frames(name):
    """Agentview frames (per 10-step chunk) of a trained task's frozen run: library/references/reach_frames*.npz."""
    if name not in _CF:
        ref = Path(__file__).resolve().parents[2] / "tools" / "perception" / "assets" / "references"
        for f in sorted(ref.glob("reach_frames*.npz")):
            d = np.load(f)
            if name in d.files:
                _CF[name] = d[name]
                break
    return _CF.get(name)


def _place_assist(m, obs, q, eef):
    """Release bottleneck fix (generic): while holding, if the hand has stalled (< 1 cm over 15 steps), descend slowly until the
    height stops changing (contact), then open the gripper and back off upward. Returns an action or None."""
    a = m.setdefault("pa", {"mode": "watch", "zs": [], "n": 0})
    holding = 0.0005 < q < 0.03
    P = m["path"]
    if a["mode"] == "watch":
        if holding and m["hold"] > 20 and len(P) > 15 and np.linalg.norm(P[-1] - P[-15]) < 0.01:
            a["mode"] = "descend"
        else:
            return None
    act = np.zeros(7, dtype=np.float32)
    a["n"] += 1
    if a["mode"] == "descend":
        a["zs"].append(float(eef[2]))
        act[2], act[6] = -0.3, 1.0
        zs = a["zs"]
        if (len(zs) > 6 and zs[-6] - zs[-1] < 0.002) or a["n"] > 60:
            a["mode"], a["n"] = "open", 0
        return act
    if a["mode"] == "open":
        act[6] = -1.0
        if a["n"] > 12:
            act[2] = 0.5
        if a["n"] > 30:
            a["mode"] = "done"
        return act
    return None


def make(subs, adapters=None, hold: int = HOLD):
    steps = [_step(x) for x in subs]
    subs = [st["instr"] for st in steps]
    if adapters is not None and not isinstance(adapters, (list, tuple)):
        adapters = [adapters] * len(subs)

    def _attach(ctx, k):
        from harness import lora
        m = ctx.memory
        if m.get("ad") is not None:
            lora.detach(ctx.policy, m["ad"]); m["ad"] = None
        path = adapters[k] if adapters is not None and k < len(adapters) else None
        if path:
            p = Path(path)
            meta = json.loads(p.with_suffix(".json").read_text())
            ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
            lora.load(ad, p.with_suffix(".pt"))
            m["ad"] = ad

    def setup(ctx):
        ctx.instruction = subs[0]
        ctx.memory.update(k=0, hold=0, held_long=False, path=[], ad=None, zg=None)
        ctx.log("subs", [st if st["until"] != "auto" or st["shift"] else st["instr"] for st in steps])
        _attach(ctx, 0)

    def program(t, obs, internals, ctx):
        m = ctx.memory
        st = steps[m["k"]]
        sh = st["shift"]
        if sh is not None:
            obs["robot0_eef_pos"] = np.asarray(obs["robot0_eef_pos"], dtype=float) - np.asarray(sh, dtype=float)
        if st["cf"]:                      # COUNTERFACTUAL SCENE (E84): the trained task's frame at this chunk index for the
            fr = _cf_frames(st["cf"])     # first cf_k chunks of the step, until the gripper closes
            i = m.setdefault("cf_i", 0)
            closed = float(obs["robot0_gripper_qpos"][0]) < 0.035
            m["cf_closed"] = m.get("cf_closed", False) or closed
            if fr is not None and i < st["cf_k"] and not m["cf_closed"]:
                obs["agentview_image"] = fr[min(i, len(fr) - 1)]
            m["cf_i"] = i + 1
        return []

    def on_step(t, obs, action, ctx):
        m = ctx.memory
        if m["k"] >= len(subs) - 1:
            if steps[m["k"]]["assist"] == "place":
                q = float(obs["robot0_gripper_qpos"][0])
                eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
                m["path"].append(eef)
                m["hold"] = m["hold"] + 1 if 0.0005 < q < 0.03 else 0
                out = _place_assist(m, obs, q, eef)
                if out is not None and m["pa"]["n"] == 1:
                    ctx.log("assist", {"t": t, "mode": m["pa"]["mode"], "eef": np.round(eef, 3).tolist()})
                return out
            return None
        q = float(obs["robot0_gripper_qpos"][0])
        m["path"].append(np.asarray(obs["robot0_eef_pos"], dtype=float))
        holding = 0.0005 < q < 0.03
        m["hold"] = m["hold"] + 1 if holding else 0
        if m["hold"] > hold:
            m["held_long"] = True
        if m["hold"] == 1:
            m["zg"] = float(m["path"][-1][2])
        P = m["path"]
        until = steps[m["k"]]["until"]
        if until == "never":
            return None
        if until == "lift":
            fire = m["hold"] >= 8 and m["zg"] is not None and P[-1][2] > m["zg"] + 0.03
            why = "lift"
        elif until == "grasp":
            fire, why = m["hold"] >= 3, "grasp"
        else:
            stalled = len(P) > 40 and np.linalg.norm(P[-1] - P[-30]) < 0.01
            released = m["held_long"] and not holding
            fire, why = released or stalled, "release" if released else "stall"
        if fire:
            released = why == "release"
            m["k"] += 1
            m.update(hold=0, held_long=False, path=[])
            ctx.instruction = subs[m["k"]]
            ctx.policy.reset()
            _attach(ctx, m["k"])
            ctx.log("switch", {"t": t, "to": subs[m["k"]], "why": why})
        return None

    def on_end(result, ctx):
        from harness import lora
        if ctx.memory.get("ad") is not None:
            lora.detach(ctx.policy, ctx.memory["ad"]); ctx.memory["ad"] = None

    return {"setup": setup, "program": program, "on_step": on_step, "on_end": on_end}


def write_program(path, subs, adapters=None, description="skill sequence", n_action_steps: int = 10) -> str:
    """Write a self-contained program file running `subs` (and optional adapters)."""
    lib = Path(__file__).resolve().parents[2]
    src = (f'"""Generated by library/adapt.py: {description}."""\nimport sys\nsys.path.insert(0, {str(lib)!r})\n'
           f'from tools.retrieval import seqprog\n\nDESCRIPTION = {description!r}\nN_ACTION_STEPS = {n_action_steps}\n'
           f'SUBS = {subs!r}\nADAPTERS = {adapters!r}\nglobals().update(seqprog.make(SUBS, ADAPTERS))\n')
    Path(path).write_text(src)
    return str(path)


def make_mux(plans, adapters=None):
    """One run, several candidates: the i-th episode of the run uses plans[i % len(plans)] (a list of sub-instructions).
    Lets the adaptation loop screen many candidates in one simulator process (one model load)."""
    progs = [make(p, None if adapters is None else adapters[i]) for i, p in enumerate(plans)]
    state = {"i": -1}

    def setup(ctx):
        state["i"] += 1
        ctx.memory["mux"] = state["i"] % len(progs)
        ctx.log("mux", {"i": state["i"], "plan": plans[ctx.memory["mux"]]})
        progs[ctx.memory["mux"]]["setup"](ctx)

    def program(t, obs, internals, ctx):
        return progs[ctx.memory["mux"]]["program"](t, obs, internals, ctx)

    def on_step(t, obs, action, ctx):
        return progs[ctx.memory["mux"]]["on_step"](t, obs, action, ctx)

    def on_end(result, ctx):
        return progs[ctx.memory["mux"]]["on_end"](result, ctx)

    return {"setup": setup, "program": program, "on_step": on_step, "on_end": on_end}


def write_mux(path, plans, adapters=None, n_action_steps: int = 10) -> str:
    lib = Path(__file__).resolve().parents[2]
    src = (f'"""Generated by library/adapt.py: candidate screen (episode i -> plan i mod n)."""\nimport sys\n'
           f'sys.path.insert(0, {str(lib)!r})\nfrom tools.retrieval import seqprog\n\nDESCRIPTION = "candidate screen"\n'
           f'N_ACTION_STEPS = {n_action_steps}\nPLANS = {plans!r}\nADAPTERS = {adapters!r}\n'
           f'globals().update(seqprog.make_mux(PLANS, ADAPTERS))\n')
    Path(path).write_text(src)
    return str(path)

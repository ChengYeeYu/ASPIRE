"""Probe: run the frozen VLA with the instruction in $INSTR (sequence with ' || ': switch to the next sub-instruction when the
previous sub-skill has released an object after holding it, or stalled). Used to screen candidate instructions."""
import os
import numpy as np

DESCRIPTION = "instruction probe"
N_ACTION_STEPS = 10
SUBS = [s.strip() for s in os.environ.get("INSTR", "").split("||") if s.strip()]


def setup(ctx):
    if SUBS:
        ctx.instruction = SUBS[0]
    ctx.memory.update(k=0, hold=0, held_long=False, path=[])
    ctx.log("subs", SUBS)


def on_step(t, obs, action, ctx):
    m = ctx.memory
    if len(SUBS) < 2 or m["k"] >= len(SUBS) - 1:
        return None
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    m["path"].append(eef)
    holding = 0.0005 < q < 0.03
    m["hold"] = m["hold"] + 1 if holding else 0
    if m["hold"] > 15:
        m["held_long"] = True
    P = np.array(m["path"])
    stalled = len(P) > 40 and np.linalg.norm(P[-1] - P[-30]) < 0.01
    released = m["held_long"] and not holding
    if released or stalled:
        m["k"] += 1
        m.update(hold=0, held_long=False, path=[])
        ctx.instruction = SUBS[m["k"]]
        ctx.policy.reset()
        ctx.log("switch", {"t": t, "to": SUBS[m["k"]], "why": "release" if released else "stall"})
    return None

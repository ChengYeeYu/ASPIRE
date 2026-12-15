"""PLACE-MEMORY BANK v8 = the session-4 GENERAL SWAP ENTRY, consolidated: place_bank7 (scene gate E83, plate spots T/A/B + learned
contrastive spot C, known-layout adapters with a lever toward their stored success points, phase-gated place memories + lever +
stall breaker toward the found plate) with the executed-motion descent radius 5 cm, spot-B memory pmB3 (39 own successes,
held-out swap 9 19/30), and the COUNTERFACTUAL-SCENE REACH (cf_reach.py, E84: the trained layout of the same instruction shown for
the first 6 reach chunks; swap 1 grasps 0/10 -> 10/10) REPLAYED ONLY for memories learned with it (spot C): on swap 8, where the
VLA's own grasp is fine, it costs (dev 3/10, 5/10 vs 7/10 without). The bank decides on the real first frame. No task id is read."""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("CF_K", "6"); os.environ.setdefault("BY_INSTR", "1")
os.environ.setdefault("DOWN_R", "0.05"); os.environ.setdefault("PLACE_B", "pmB3")
DESCRIPTION = "general swap entry v8: counterfactual-scene reach + place-memory bank v7 (pmB3, descent radius 5 cm)"
N_ACTION_STEPS = 10
CF = os.environ.get("CF", "1") == "1"
CF_GROUPS = set(os.environ.get("CF_GROUPS", "C").split(","))   # memories learned WITH the counterfactual reach replay it
def _mod(name):
    s = importlib.util.spec_from_file_location(f"{name}_v8", HERE / f"{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R = _mod("cf_reach"); B = _mod("place_bank7")


def setup(ctx):
    B.setup(ctx)
    if CF:
        R.setup(ctx)


def program(t, obs, internals, ctx):
    out = B.program(t, obs, internals, ctx)
    if CF and str(ctx.memory.get("group")) in CF_GROUPS:
        R.program(t, obs, internals, ctx)
    return out


def on_step(t, obs, action, ctx):
    if CF:
        R.on_step(t, obs, action, ctx)
    return B.on_step(t, obs, action, ctx)


def on_end(result, ctx):
    B.on_end(result, ctx)

"""COUNTERFACTUAL-SCENE REACH (session 4, E84): objects moved ELSEWHERE in the scene bias the VLA's early reach (~3 cm), and the
policy then commits to the error through its own state, grasping air (swap 1). For the first K chunks of the reach the program
shows the policy the most similar TRAINED layout's agentview frame at the same chunk index (retrieved by the E83 VLM-L2 scene key
among the trained spatial layouts; tools/perception/assets/references/reach_frames.npz, 10-step frozen recordings) instead of the real one; the
wrist image and the state stay real, and from chunk K (or once the gripper closes) the real scene is shown again.
Used by tools/place_memory/run_place_bank.py. Env: CF_K (chunks, default 4), BY_INSTR (1: choose the trained layout whose trained
instruction equals the current one). No task id is read. Weights: tools/perception/assets/references/reach_frames.npz,
tools/place_memory/assets/scene_keys.pt."""
import os
from pathlib import Path

import numpy as np
import torch

from tools.place_memory import placemem

DESCRIPTION = "counterfactual trained-layout agentview for the first K reach chunks (retrieved by scene key)"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
ASSETS = LIB / "tools" / "place_memory" / "assets"
REF = LIB / "tools" / "perception" / "assets" / "references"


def setup(ctx):
    st = ctx.memory
    st["cf_frames"] = dict(np.load(REF / "reach_frames.npz"))
    st["cf_skeys"] = {n: v for n, v in torch.load(ASSETS / "scene_keys.pt").items() if n.startswith("libero_spatial__")}
    st.update(cf_k=0, cf_seq=None, cf_closed=False,                 # env read here: callers set defaults after import
              cf_K=int(os.environ.get("CF_K", "4")), cf_by_instr=os.environ.get("BY_INSTR", "0") == "1")


def program(t, obs, internals, ctx):
    st = ctx.memory
    if st["cf_seq"] is None and st["cf_by_instr"]:            # the trained layout whose trained instruction equals the current one (general
        import json                              # knowledge of the training set; no task id): libero_spatial only
        tr = json.load(open(LIB / "tools" / "language" / "assets" / "trained_instructions.json"))["libero_spatial"]
        if ctx.instruction in tr:
            n = f"libero_spatial__{tr.index(ctx.instruction)}"; st["cf_seq"] = st["cf_frames"][n]
            ctx.log("cf_reach", {"layout": n, "by": "instruction"})
    if st["cf_seq"] is None:
        n, s = placemem.best_cosine(placemem.layout_key(ctx, obs), st["cf_skeys"])
        st["cf_seq"] = st["cf_frames"][n]
        ctx.log("cf_reach", {"layout": n, "cos": round(s, 3)})
    if st["cf_k"] < st["cf_K"] and not st["cf_closed"]:
        obs["agentview_image"] = st["cf_seq"][min(st["cf_k"], len(st["cf_seq"]) - 1)]
    st["cf_k"] += 1
    return []


def on_step(t, obs, action, ctx):
    if float(obs["robot0_gripper_qpos"][0]) < 0.035:
        ctx.memory["cf_closed"] = True
    return None

"""LIBRARY REUSE BY RETRIEVAL (AdapterBank switched by an internal signal). Several self-distilled adapters (E50: spatial_swap 2, 4,
5) sit behind one set of LoRA slots (steer.lora.AdapterBank). At the first chunk the program reads the VLA's own VLM layer-2
activations of the agentview image tokens (64 x 960, un-pooled; E53: 97% layout accuracy) and retrieves the nearest stored
class key (library/adapters/bank_keys.pt, built from development episodes 0-9 by lab/e56_bank_keys_build.py):
  a swap layout -> its adapter + the descend assist (z knob when the hand stalls after the transport, E54);
  a TRAINED layout (same instruction!) -> adapter OFF: the frozen VLA, untouched.
The program never reads the suite or task id: the decision WHICH adapter (or none) comes from the network's own activations.
Env: MIN_MARGIN (cosine margin over the runner-up below which the adapter stays off), ASSIST (descend | none)."""
import os
from pathlib import Path

import numpy as np
import torch

from steer import lora
from steer.hooks import layers
from tools.knobs import knobs

DESCRIPTION = "AdapterBank of self-distilled swap adapters, retrieved per episode from VLM-L2 image-token activations (trained layouts -> no adapter) + descend assist"
N_ACTION_STEPS = 10
AD = Path(__file__).resolve().parents[1] / "weights" / "adapters"
MIN_MARGIN = float(os.environ.get("MIN_MARGIN", "0.0"))
ASSIST = os.environ.get("ASSIST", "descend")


def setup(ctx):
    st = ctx.memory
    keys = torch.load(AD / "bank_keys.pt")
    bank = lora.AdapterBank(ctx.policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
    for c, v in keys.items():
        if v["adapter"] and v["adapter"] not in bank.adapters:
            bank.add(v["adapter"], str(AD / f"{v['adapter']}.pt"))
    st.update(keys=keys, bank=bank, cls=None, K=knobs.load("transport", 0), vec=None, hold=0, grasp_xy=None, z0=None,
              latched=False, prev=None, nstall=0, descend=False)
    knobs.install(ctx, 0, lambda: st["vec"])


def _key(ctx, obs):
    cap = {}
    def grab(m, i, o):                           # store only (a forward hook that returns a value replaces the output)
        if "k" not in cap:
            cap["k"] = o.detach()[0, 0:64].float().flatten()
    h = layers(ctx.policy, "vlm")[2].mlp.register_forward_hook(grab)
    try:
        knobs.predict(ctx, obs)
    finally:
        h.remove()
    k = cap["k"]
    return k / k.norm()


def program(t, obs, internals, ctx):
    st = ctx.memory
    if st["cls"] is None:
        k = _key(ctx, obs)
        sims = {c: float(k @ v["key"].to(k.device) / v["key"].norm()) for c, v in st["keys"].items()}
        order = sorted(sims, key=sims.get, reverse=True)
        best, margin = order[0], sims[order[0]] - sims[order[1]]
        st["cls"] = best
        ad = st["keys"][best]["adapter"] if margin >= MIN_MARGIN else None
        st["adapter"] = ad
        st["bank"].use(ad)
        ctx.log("retrieval", {"class": best, "adapter": ad, "margin": round(margin, 4),
                              "sims": {c: round(s, 4) for c, s in sims.items()}})
    if not st["adapter"] or ASSIST != "descend":
        return []
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    on = st["hold"] >= 5 and st["z0"] is not None and eef[2] > st["z0"] + 0.03
    on = (on or st["latched"]) and st["hold"] > 0
    st["latched"] = on
    prev, st["prev"] = st["prev"], eef.copy()
    if not on:
        st["vec"] = None
        return []
    moved = np.linalg.norm(eef[:2] - st["grasp_xy"]) > 0.10
    st["nstall"] = st["nstall"] + 1 if (prev is not None and moved and np.linalg.norm(eef - prev) < 0.015) else 0
    if st["nstall"] >= 2 and not st["descend"]:
        st["descend"] = True
        ctx.log("descend", {"t": t})
    st["vec"] = knobs.vector(st["K"], z=-0.08) if st["descend"] else None
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0005 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]; st["grasp_xy"] = eef[:2].copy()
    elif q >= 0.03:
        st["hold"] = 0
    return None


def on_end(result, ctx):
    ctx.memory["bank"].close()

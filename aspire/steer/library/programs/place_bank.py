"""PLACE-MEMORY BANK (session 4): ONE general entry for swapped layouts, no task id, decided from the policy's own activations.
Level 1, WHERE IS THE PLATE (E73b): the policy's SigLIP patch features in a 3x3-patch disc at each known plate pixel are compared
with stored keys (library/adapters/place_keys.npy: T = trained layouts, A = swap-2/5 plate spot, B = swap-7 spot; 82/82 frames
right on layouts with a known spot, incl. layouts never used for keys). T, or no non-T score >= MIN_SCORE -> frozen VLA untouched.
Level 2, KNOWN LAYOUT? (E75): VLM-L2 un-pooled agentview key vs the stored swap-layout keys (bank_keys.pt) of that plate group:
cosine >= KNOWN (own layouts 0.75-0.86, new layouts <= 0.73) -> that layout's own whole-trajectory adapter (+ descend assist);
otherwise -> the group's PLACE-MEMORY adapter switched on only after the frozen VLA has grasped and lifted (E72: attached from
the start a foreign adapter makes the bowl slip during the lift) + descend assist.
Env: MIN_SCORE, KNOWN, HOLD_ON, MODE (auto | place: always the place-memory path, for ablations)."""
import os
from pathlib import Path

import numpy as np
import torch

from steer import lora
from steer.hooks import layers
from tools.knobs import knobs
from tools.perception import scene

DESCRIPTION = "place-memory bank: plate location from the policy's own vision features -> known-layout adapter or phase-gated place-memory adapter (no task id)"
N_ACTION_STEPS = 10
AD = Path(__file__).resolve().parents[1] / "weights" / "adapters"
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.65"))
KNOWN = float(os.environ.get("KNOWN", "0.76"))
HOLD_ON = int(os.environ.get("HOLD_ON", "20"))
MODE = os.environ.get("MODE", "auto")
GROUPS = {"A": {"place": "kbdistil_swap2_expert",
                "known": {"swap2": "kbdistil_swap2_expert", "swap4": "kbdistil_all_swap4_expert", "swap5": "kbdistil_r3_swap5_expert"}},
          "B": {"place": None, "known": {}}}


def setup(ctx):
    st = ctx.memory
    st["pkeys"] = np.load(AD / "place_keys.npy", allow_pickle=True).item()
    st["lkeys"] = torch.load(AD / "bank_keys.pt")
    bank = lora.AdapterBank(ctx.policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
    names = {g["place"] for g in GROUPS.values() if g["place"]} | {a for g in GROUPS.values() for a in g["known"].values()}
    for n in names:
        bank.add(n, str(AD / f"{n}.pt"))
    st.update(bank=bank, decided=False, adapter=None, gated=False, on=False, K=knobs.load("transport", 0), vec=None, hold=0,
              grasp_xy=None, z0=None, latched=False, prev=None, nstall=0, descend=False)
    knobs.install(ctx, 0, lambda: st["vec"])


def _lkey(ctx, obs):
    cap = {}
    def grab(m, i, o):
        if "k" not in cap:
            cap["k"] = o.detach()[0, 0:64].float().flatten()
    h = layers(ctx.policy, "vlm")[2].mlp.register_forward_hook(grab)
    try:
        knobs.predict(ctx, obs)
    finally:
        h.remove()
    return cap["k"] / cap["k"].norm()


def _decide(ctx, obs):
    st = ctx.memory
    F = scene.patch_features(ctx.vla, obs["agentview_image"])
    sc = {}
    for k, m in st["pkeys"].items():
        f = F[scene.disc_mask(m["px"], 1)].mean(0)
        sc[k] = float(f @ m["key"] / np.linalg.norm(f))
    best = max(sc, key=sc.get)
    group = best if best != "T" and sc[best] >= MIN_SCORE else None
    info = {"plate_scores": {k: round(v, 3) for k, v in sc.items()}, "group": group}
    ad, gated = None, False
    if group:
        g = GROUPS[group]
        if g["known"] and MODE == "auto":
            k = _lkey(ctx, obs)
            ls = {c: float(k @ st["lkeys"][c]["key"].to(k.device) / st["lkeys"][c]["key"].norm()) for c in g["known"]}
            c = max(ls, key=ls.get); info["layout_sims"] = {a: round(b, 3) for a, b in ls.items()}
            if ls[c] >= KNOWN:
                ad = g["known"][c]; info["known"] = c
        if ad is None and g["place"]:
            ad, gated = g["place"], True
    st.update(adapter=ad, gated=gated, decided=True)
    st["bank"].use(None if gated else ad); st["on"] = bool(ad) and not gated
    info.update(adapter=ad, gated=gated)
    ctx.log("place_bank", info)


def program(t, obs, internals, ctx):
    st = ctx.memory
    if not st["decided"]:
        _decide(ctx, obs)
    if not st["adapter"]:
        return []
    if st["gated"] and not st["on"] and st["hold"] >= HOLD_ON:
        st["bank"].use(st["adapter"]); st["on"] = True
        ctx.log("adapter_on", {"t": t})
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

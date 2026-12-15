"""PLACE-MEMORY BANK v2 (session 4) = place_bank.py + PLATE SEARCH + FEEDBACK LEVER. The stored plate keys are slid over the
whole frame (E76: mean SigLIP feature of every 3x3-patch disc vs the mean plate key; argmax = plate pixel, right on trained, spot-A,
swap 1 and swap 3 frames; misses the far spot B and the plate on the stove); the plate pixel backprojected at z 0.95 approximates
the gripper's place point (A: 0.092, 0.014 vs measured 0.08, 0.00). After the transport, near placing height, the 8-knob lever
(expert L0, E42) integrates FB x (goal - hand) (dest_swap_kb's internal feedback, with the goal from the plate search instead of
tracking) and the gripper knob releases when the hand settles within REL_RADIUS. LEVER=0 -> exactly place_bank.py.
v1 doc follows.
PLACE-MEMORY BANK (session 4): ONE general entry for swapped layouts, no task id, decided from the policy's own activations.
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
LEVER = os.environ.get("LEVER", "1") == "1"
NEAREST = os.environ.get("NEAREST", "1") == "1"
SCENE_MIN = float(os.environ.get("SCENE_MIN", "0.62"))
FB = float(os.environ.get("FB", "0.5"))
REL_RADIUS = float(os.environ.get("REL_RADIUS", "0.03"))
REL_DOSE = float(os.environ.get("REL_DOSE", "-1.5"))
CLIP = float(os.environ.get("CLIP", "0.2"))
ZP = 0.95                                     # gripper height at placing contact (success end points 0.93-0.98)
GROUPS = {"A": {"place": "kbdistil_swap2_expert",
                "known": {"swap2": "kbdistil_swap2_expert", "swap4": "kbdistil_all_swap4_expert", "swap5": "kbdistil_r3_swap5_expert"}},
          "B": {"place": os.environ.get("PLACE_B") or None, "known": {}}}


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
    if SCENE_MIN > 0:                            # E79b scene gate: a scene unlike every stored spatial layout (goal-suite scenes: max
        k = _lkey(ctx, obs)                      # cosine <= 0.61; spatial layouts handled here >= 0.64) -> no memory applies
        st["scene_sim"] = max(float(k @ v["key"].to(k.device) / v["key"].norm()) for v in st["lkeys"].values())
        if st["scene_sim"] < SCENE_MIN:
            best = "T"
    from scipy import ndimage
    Kp = np.stack([m["key"] for m in st["pkeys"].values()]).mean(0); Kp /= np.linalg.norm(Kp)
    box = ndimage.uniform_filter(F, size=(3, 3, 1), mode="nearest"); box /= np.linalg.norm(box, axis=-1, keepdims=True)
    s = box @ Kp; s[:6] = -1
    r, c = np.unravel_index(np.argmax(s), s.shape)
    st["goal"] = scene.backproject((c * 8 + 4, r * 8 + 4), ZP)[:2]
    group = best if best != "T" and sc[best] >= MIN_SCORE else None
    info = {"scene_sim": round(st.get("scene_sim", -1), 3), "goal": np.round(st["goal"], 3).tolist(), "plate_scores": {k: round(v, 3) for k, v in sc.items()}, "group": group}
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
    if group:                                    # a matched location memory gives its own goal (search misses spot B, E76)
        m = st["pkeys"][group]
        st["goal"] = np.asarray(m["goal"]) if "goal" in m else scene.backproject(m["px"], ZP)[:2]; info["goal"] = np.round(st["goal"], 3).tolist()
    T_GOAL = np.array([0.085, 0.187])            # the trained plate spot (plate pixel T backprojected at ZP)
    st["lever_only"] = LEVER and ad is None and np.linalg.norm(st["goal"] - T_GOAL) > 0.10 and st.get("scene_sim", 1) >= SCENE_MIN
    if st["lever_only"] and NEAREST:             # new plate spot: start from the NEAREST stored place memory (if nearer than the
        spots = {g: (np.asarray(st["pkeys"][g]["goal"]) if "goal" in st["pkeys"][g] else scene.backproject(st["pkeys"][g]["px"], ZP)[:2])
                 for g in GROUPS if GROUPS[g]["place"]}                    # trained spot), then the lever covers the rest
        if spots:
            g = min(spots, key=lambda k: np.linalg.norm(spots[k] - st["goal"]))
            if np.linalg.norm(spots[g] - st["goal"]) < np.linalg.norm(T_GOAL - st["goal"]):
                ad, gated = GROUPS[g]["place"], True; info["nearest"] = g
    info["lever_only"] = st["lever_only"]
    st.update(adapter=ad, gated=gated, decided=True)
    st["bank"].use(None if gated else ad); st["on"] = bool(ad) and not gated
    info.update(adapter=ad, gated=gated)
    ctx.log("place_bank", info)


def program(t, obs, internals, ctx):
    st = ctx.memory
    if not st["decided"]:
        _decide(ctx, obs)
    if not st["adapter"] and not st["lever_only"]:
        return []
    if st["adapter"] and st["gated"] and not st["on"] and st["hold"] >= HOLD_ON:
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
    cmd = {}
    if st["descend"]:
        cmd["z"] = -0.08
    lever_ok = st["gated"] or st["lever_only"]   # not with a known layout's own adapter (it re-memorised its own place point;
                                                 # swap 4 dev 4/10 -> 1/10 with the lever: its grasp holds the bowl ~7 cm off-centre)
    if LEVER and lever_ok and st.get("goal") is not None and moved and eef[2] < ZP + 0.08:
        err = st["goal"] - eef[:2]
        st["dose"] = np.clip(st.get("dose", np.zeros(2)) + FB * err, -CLIP, CLIP)
        cmd["x"], cmd["y"] = float(st["dose"][0]), float(st["dose"][1])
        st["settled"] = st.get("settled", 0) + 1 if (np.linalg.norm(err) < REL_RADIUS and eef[2] < ZP + 0.03) else 0
        if st["settled"] >= 2 and not st.get("release"):
            st["release"] = True; ctx.log("release_lever", {"t": t, "eef": np.round(eef, 3).tolist()})
        if st.get("release"):
            cmd["grip"] = REL_DOSE
        ctx.log("fb", {"t": t, "err_cm": np.round(err * 100, 1).tolist(), "dose_cm": np.round(st["dose"] * 100, 1).tolist()})
    st["vec"] = knobs.vector(st["K"], **cmd) if cmd else None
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

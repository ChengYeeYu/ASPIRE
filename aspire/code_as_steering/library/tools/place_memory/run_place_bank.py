"""Place-memory bank: the general entry for swapped layouts (*_swap). No task id is read; every decision comes from the
policy's own activations on the first frame.

Flattened from place_bank -> v2 -> v3 -> v5 -> v6 -> v7 -> v8 (old versions: experiments/2026-10-31_s4_place-memory/programs/,
full history in that session's README.md and JOURNAL.md). What it does:
  1. Where is the plate (E73b, E76, E86): SigLIP patch features at stored plate spots (T = trained, A, B, contrastive C) and a
     plate search over the whole frame. Trained spot or no match -> frozen VLA.
  2. Scene gate (E83): VLM-L2 layout key vs all known spatial layouts; below SCENE_MIN -> no memory.
  3. Known layout (E75): layout key vs stored swap layouts of that plate group; >= KNOWN -> that layout's self-distilled adapter,
     with a lever toward its stored success point (v6).
  4. New layout at a stored spot: that spot's place-memory adapter, switched on only after grasp and lift (E72), plus the 8-knob
     feedback lever toward the found plate, a stall breaker on the executed-motion knobs for far goals (E81b) and a descent
     inside DOWN_R of the goal.
  5. Counterfactual-scene reach (E84, tools/place_memory/cf_reach.py): for memories learned with it (CF_GROUPS, spot C) the policy
     sees the matching trained layout for the first CF_K reach chunks.
v8 defaults: descent radius 5 cm, spot-B memory pmB3, CF_K 6, BY_INSTR 1.
Env knobs are listed below; BANK_MODE=place forces the place-memory path (ablation). Weights: tools/place_memory/assets/ (place
memories, keys), tools/adapters/assets/ (known-layout adapters)."""
import os
from pathlib import Path

import numpy as np
import torch

from harness import lora
from harness.hooks import layers
from tools.knobs import knobs
from tools.perception import scene
from tools.place_memory import cf_reach

DESCRIPTION = "place-memory bank: plate location from the policy's own vision features -> known-layout adapter or phase-gated place-memory adapter (no task id)"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
PM = LIB / "tools" / "place_memory" / "assets"     # place-memory adapters (pm*) and the plate-spot, layout and scene keys
AD = LIB / "tools" / "adapters" / "assets"          # self-distilled known-layout adapters (kbdistil_*)
KEYS = PM
os.environ.setdefault("CF_K", "6")
os.environ.setdefault("BY_INSTR", "1")
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.65"))
KNOWN = float(os.environ.get("KNOWN", "0.76"))
HOLD_ON = int(os.environ.get("HOLD_ON", "20"))
MODE = os.environ.get("BANK_MODE", "auto")
LEVER = os.environ.get("LEVER", "1") == "1"
NEAREST = os.environ.get("NEAREST", "1") == "1"
EARLY = os.environ.get("EARLY", "1") == "1"
FAR = float(os.environ.get("FAR", "0.20"))
NOMEM = os.environ.get("NOMEM", "0") == "1"
LEVER_EARLY = os.environ.get("LEVER_EARLY", "0") == "1"   # lever from the lift (no place memory carries the bowl away first)
HOLD_GRIP = float(os.environ.get("HOLD_GRIP", "1.0"))      # stall breaker only for goals farther than this from the trained plate spot
SCENE_MIN = float(os.environ.get("SCENE_MIN", "0.66"))
EARLY_GAIN = float(os.environ.get("EARLY_GAIN", "0.7"))
STALL_K = int(os.environ.get("STALL_K", "1"))
KNOWN_LEVER = os.environ.get("KNOWN_LEVER", "1") == "1"
KNOWN_GOALS = {"swap2": (0.094, 0.081), "swap4": (0.080, 0.091), "swap5": (0.079, -0.010)}
C_MIN = float(os.environ.get("C_MIN", "0.45"))
LEVER_AFTER_STALL = os.environ.get("LEVER_AFTER_STALL", "0") == "1"
LEVER_DEAD = float(os.environ.get("LEVER_DEAD", "0"))   # > 0: the lever integrates only errors above it, and no release lever
GOAL_XY = tuple(float(x) for x in os.environ["GOAL_XY"].split(",")) if os.environ.get("GOAL_XY") else None
DOWN_R = float(os.environ.get("DOWN_R", "0.05"))   # radius around the goal inside which the executed-motion descent replaces the stall breaker
HOLD_MIN = float(os.environ.get("HOLD_MIN", "0.0015"))
FB = float(os.environ.get("FB", "0.5"))
REL_RADIUS = float(os.environ.get("REL_RADIUS", "0.03"))
REL_DOSE = float(os.environ.get("REL_DOSE", "-1.5"))
CLIP = float(os.environ.get("CLIP", "0.3"))
CF = os.environ.get("CF", "1") == "1"
CF_GROUPS = set(os.environ.get("CF_GROUPS", "C").split(","))   # memories learned WITH the counterfactual reach replay it
ZP = 0.95                                     # gripper height at placing contact (success end points 0.93-0.98)
GROUPS = {"A": {"place": os.environ.get("PLACE_A", "kbdistil_swap2_expert"),
                "known": {"swap2": "kbdistil_swap2_expert", "swap4": "kbdistil_all_swap4_expert", "swap5": "kbdistil_r3_swap5_expert"}},
          "B": {"place": os.environ.get("PLACE_B", "pmB3") or None, "known": {}},
          "C": {"place": os.environ.get("PLACE_C", "pmC1") or None, "known": {}}}


def setup(ctx):
    st = ctx.memory
    st["pkeys"] = np.load(KEYS / "place_keys_v2.npy", allow_pickle=True).item()
    st["lkeys"] = torch.load(KEYS / "bank_keys.pt")
    st["skeys"] = torch.load(KEYS / "scene_keys.pt")
    bank = lora.AdapterBank(ctx.policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
    names = {g["place"] for g in GROUPS.values() if g["place"]} | {a for g in GROUPS.values() for a in g["known"].values()}
    for n in names:
        bank.add(n, str(PM / f"{n}.pt" if (PM / f"{n}.pt").exists() else AD / f"{n}.pt"))
    st.update(bank=bank, decided=False, adapter=None, gated=False, on=False, K=knobs.load("transport", 0), KE=knobs.load("transport", 0, kind="early"), vec=None, hold=0,
              grasp_xy=None, z0=None, latched=False, prev=None, nstall=0, descend=False)
    knobs.install(ctx, 0, lambda: st["vec"])
    if CF:
        cf_reach.setup(ctx)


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


def _use(ctx, name):
    ctx.memory["bank"].use(name)


def _decide(ctx, obs):
    st = ctx.memory
    F = scene.patch_features(ctx.vla, obs["agentview_image"])
    sc = {}
    for k, m in st["pkeys"].items():
        f = F[scene.disc_mask(m["px"], 1)].mean(0); f = f / np.linalg.norm(f)
        if "key_c" in m:                         # contrastive memory (E86): only counts above C_MIN, then wins outright
            fc = f - m["bg"]; s = float(fc @ m["key_c"] / np.linalg.norm(fc))
            sc[k] = 2.0 + s if s >= C_MIN else -1.0
        else:
            sc[k] = float(f @ m["key"])
    best = max(sc, key=sc.get)
    if NOMEM:                                    # no stored memory applies (e.g. another scene type): plate search + lever only
        best = "T"
    if SCENE_MIN > 0 and not NOMEM:              # E83 scene gate: max VLM-L2 layout-key cosine to every known spatial layout (goal-suite
        k = _lkey(ctx, obs)                      # scenes <= 0.61; spatial layouts, leave-one-layout-out >= 0.715) -> else no memory
        st["scene_sim"] = max(float(k @ v.to(k.device) / v.norm()) for v in st["skeys"].values())
        if st["scene_sim"] < SCENE_MIN:
            best = "T"
    from scipy import ndimage
    Kp = np.stack([m["key"] for m in st["pkeys"].values() if "key_c" not in m]).mean(0); Kp /= np.linalg.norm(Kp)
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
                if KNOWN_LEVER and c in KNOWN_GOALS:
                    st["known_goal"] = np.array(KNOWN_GOALS[c])
        if ad is None and g["place"]:
            ad, gated = g["place"], True
    if group:                                    # a matched location memory gives its own goal (search misses spot B, E76)
        m = st["pkeys"][group]
        st["goal"] = np.asarray(m["goal"]) if "goal" in m else scene.backproject(m["px"], ZP)[:2]; info["goal"] = np.round(st["goal"], 3).tolist()
    if GOAL_XY is not None:                      # a memory given as a goal only (no key / adapter yet): teacher runs for new spots
        st["goal"] = np.array(GOAL_XY); info["goal"] = list(GOAL_XY); group = None; ad, gated = None, False
    T_GOAL = np.array([0.085, 0.187])            # the trained plate spot (plate pixel T backprojected at ZP)
    st["lever_only"] = LEVER and ad is None and np.linalg.norm(st["goal"] - T_GOAL) > 0.10 and (NOMEM or st.get("scene_sim", 1) >= SCENE_MIN)
    if st["lever_only"] and NEAREST:             # new plate spot: start from the NEAREST stored place memory (if nearer than the
        spots = {g: (np.asarray(st["pkeys"][g]["goal"]) if "goal" in st["pkeys"][g] else scene.backproject(st["pkeys"][g]["px"], ZP)[:2])
                 for g in GROUPS if GROUPS[g]["place"]}                    # trained spot), then the lever covers the rest
        if spots:
            g = min(spots, key=lambda k: np.linalg.norm(spots[k] - st["goal"]))
            if np.linalg.norm(spots[g] - st["goal"]) < np.linalg.norm(T_GOAL - st["goal"]):
                ad, gated = GROUPS[g]["place"], True; info["nearest"] = g
    info["lever_only"] = st["lever_only"]
    if st.get("known_goal") is not None:
        st["goal"] = st["known_goal"]; info["goal"] = np.round(st["goal"], 3).tolist()
    st.update(adapter=ad, gated=gated, decided=True, group=group)
    _use(ctx, None if gated else ad); st["on"] = bool(ad) and not gated
    info.update(adapter=ad, gated=gated)
    ctx.log("place_bank", info)


def program(t, obs, internals, ctx):
    st = ctx.memory
    if not st["decided"]:
        _decide(ctx, obs)
    if CF and str(st.get("group")) in CF_GROUPS:
        cf_reach.program(t, obs, internals, ctx)
    if not st["adapter"] and not st["lever_only"]:
        return []
    if st["adapter"] and st["gated"] and not st["on"] and st["hold"] >= HOLD_ON:
        _use(ctx, st["adapter"]); st["on"] = True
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
    near = st.get("goal") is None or np.linalg.norm(st["goal"] - eef[:2]) < 0.05
    if st["nstall"] >= 2 and not st["descend"] and (near or not LEVER_EARLY):
        st["descend"] = True
        ctx.log("descend", {"t": t})
    cmd = {}
    if st["descend"]:
        cmd["z"] = -0.08
    lever_ok = st["gated"] or st["lever_only"] or st.get("known_goal") is not None   # not with a known layout's own adapter (it re-memorised its own place point;
                                                 # swap 4 dev 4/10 -> 1/10 with the lever: its grasp holds the bowl ~7 cm off-centre)
    if LEVER_AFTER_STALL and st["gated"] and not st["descend"]:
        lever_ok = False                         # let the place memory try first; correct only once it has stalled
    if LEVER and lever_ok and st.get("goal") is not None and (LEVER_EARLY or (moved and eef[2] < ZP + 0.08)):
        err = st["goal"] - eef[:2]
        if np.linalg.norm(err) > LEVER_DEAD:      # deadband: small errors are left to the memory (plate contact anywhere counts)
            st["dose"] = np.clip(st.get("dose", np.zeros(2)) + FB * err, -CLIP, CLIP)
        else:
            st.setdefault("dose", np.zeros(2))
        cmd["x"], cmd["y"] = float(st["dose"][0]), float(st["dose"][1])
        st["settled"] = st.get("settled", 0) + 1 if (np.linalg.norm(err) < REL_RADIUS and eef[2] < ZP + 0.03) else 0
        if st["settled"] >= 2 and not st.get("release") and LEVER_DEAD == 0:
            st["release"] = True; ctx.log("release_lever", {"t": t, "eef": np.round(eef, 3).tolist()})
        if st.get("release"):
            cmd["grip"] = REL_DOSE
        elif LEVER_EARLY and np.linalg.norm(err) > 0.05:
            cmd["grip"] = HOLD_GRIP              # keep the gripper closed until near the goal (the memorised spot opens it)
        ctx.log("fb", {"t": t, "err_cm": np.round(err * 100, 1).tolist(), "dose_cm": np.round(st["dose"] * 100, 1).tolist()})
        prog = (np.linalg.norm(st["goal"] - prev[:2]) - np.linalg.norm(err)) if prev is not None else 1.0   # progress toward the goal
        st["nstall_e"] = st.get("nstall_e", 0) + 1 if prog < 0.015 else 0
        far = np.linalg.norm(st["goal"] - np.array([0.085, 0.187])) > FAR      # beyond the capture radius of the trained spot
        if EARLY and far and np.linalg.norm(err) > DOWN_R and st["nstall_e"] >= STALL_K and not st.get("release"):
            step = EARLY_GAIN * err
            step = step * min(1.0, 0.04 / max(np.linalg.norm(step), 1e-6))
            st["early"] = knobs.vector(st["KE"], x10=float(step[0]), y10=float(step[1]))
            ctx.log("early", {"t": t, "cmd_cm": np.round(step * 100, 1).tolist()})
        elif EARLY and far and np.linalg.norm(err) <= DOWN_R and eef[2] > ZP + 0.015 and not st.get("release"):
            st["early"] = knobs.vector(st["KE"], z10=-0.04)          # over the goal but high: executed-motion descent (E61 gate shut)
            ctx.log("early_down", {"t": t, "z": round(float(eef[2]), 3)})
        else:
            st["early"] = None
    else:
        st["early"] = None
    v = knobs.vector(st["K"], **cmd) if cmd else None
    if st.get("early") is not None:
        v = st["early"] if v is None else v + st["early"]
    st["vec"] = v
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    if CF:
        cf_reach.on_step(t, obs, action, ctx)
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if HOLD_MIN < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]; st["grasp_xy"] = eef[:2].copy()
    elif q >= 0.03:
        st["hold"] = 0
    return None


def on_end(result, ctx):
    ctx.memory["bank"].close()

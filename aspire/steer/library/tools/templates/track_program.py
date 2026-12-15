"""ADAPTATION-ONLY data generator (not internal: it replaces actions): a TRACKING TEACHER built from one demonstration (DART).

Executed action = demo action + Kp * (demo end-effector path - current position) + temporally correlated noise; the LABEL saved
for training is the clean corrective action (demo action + correction, no noise). The noise pushes the robot off the demo path,
the labels show how to come back: the compiled adapter learns to correct its own drift (s6_v7 task 18: the adapter trained on
open-loop replays drifted 7 cm off the grasp point and never grasped). Writes OUT_DIR/episode_<n>.npz (--save-obs format,
labels in "actions") with the success flag. DEMO_PATH / OUT_DIR / NOISE_STD / KP are filled in when generated.
"""
from pathlib import Path

import numpy as np

DESCRIPTION = "demo tracking teacher with DART noise (adaptation data generator)"
N_ACTION_STEPS = 10
DEMO = Path("DEMO_PATH")
OUT = Path("OUT_DIR")
NOISE = float("NOISE_STD")      # action units, OU-correlated, xyz only
REF = "REF_PATH"               # per-step eef path (.npy) of a successful open-loop replay; "" = demo chunk starts
KP = float("KP")                # action units per metre (0.012 m per unit per step: KP 20 closes an error in ~4 steps)
KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def setup(ctx):
    z = np.load(DEMO)
    acts, ts, pos = z["actions"], z["t"], z["robot0_eef_pos"]
    steps = np.arange(1, len(acts) + 1)
    ref = np.stack([np.interp(steps, ts, pos[:, d]) for d in range(3)], 1)   # demo eef at every step (cuts corners: 1-2 cm)
    if REF:
        r = np.load(REF)
        ref[: len(r)] = r[: len(ref)]
    m = ctx.memory
    m.update(acts=acts, ref=ref, rng=np.random.default_rng(), ou=np.zeros(3), instr=str(z["instruction"]),
             saved={k: [] for k in KEYS} | {"t": [], "actions": []}, eef=[])


def on_step(t, obs, action, ctx):
    m = ctx.memory
    if (t - 1) % N_ACTION_STEPS == 0:
        m["saved"]["t"].append(t)
        for k in KEYS:
            m["saved"][k].append(np.array(obs[k]))
    m["eef"].append(np.array(obs["robot0_eef_pos"]))
    acts, ref = m["acts"], m["ref"]
    if t - 1 >= len(acts):
        m["saved"]["actions"].append(np.array(action, dtype=np.float32))
        return None
    a = acts[t - 1].astype(np.float64).copy()
    # same-time error (a look-ahead adds a velocity bias: E110 first try, tracking without noise 4/8 vs open loop 12/12)
    a[:3] += KP * (ref[t - 1] - np.asarray(obs["robot0_eef_pos"]))
    a[:3] = np.clip(a[:3], -1, 1)
    m["saved"]["actions"].append(a.astype(np.float32))
    m["ou"] = 0.85 * m["ou"] + np.sqrt(1 - 0.85 ** 2) * m["rng"].normal(0, NOISE, 3)
    ex = a.copy()
    ex[:3] = np.clip(ex[:3] + m["ou"], -1, 1)
    return ex


def on_end(result, ctx):
    s = ctx.memory["saved"]
    if not s["t"]:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"episode_{result['episode']}.npz", instruction=ctx.memory["instr"],
                        success=bool(result["success"]), **{k: np.stack(v) for k, v in s.items()})
    np.save(OUT / f"eef_{result['episode']}.npy", np.stack(ctx.memory["eef"]))

#!/usr/bin/env python3
"""One-demonstration specification channel: LIBERO-90 human demos replayed in our environment.

  .venv/bin/python scripts/pipeline/demos.py --tasks 0-89 --per-task 3

For each LIBERO-90 task, reads demo_0..demo_{k-1} (actions and the initial simulator state only, by ranged reads from
yifengzhu-hf/LIBERO-datasets), replays the actions in our environment from that initial state, and saves the episode in the
same format as run_program --save-obs (observations every 10 steps, every executed action, success flag, the task's
instruction): outputs/demos/libero_90__<task>/demo_<k>.npz. The harness reads the demo's simulator state to replay it (the
demonstrator's side); programs never see it, only the replayed observations and actions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from harness.rollout import load_task, make_env, parse_episodes  # noqa: E402

REPO = "datasets/yifengzhu-hf/LIBERO-datasets/libero_90"
OUT = HERE / "outputs" / "demos"
EVERY = 10


def fetch(name: str, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    out = []
    with fs.open(f"{REPO}/{name}_demo.hdf5", "rb", block_size=2**20) as f, h5py.File(f, "r") as h:
        for i in range(k):
            g = h["data"][f"demo_{i}"]
            out.append((g["actions"][()].astype(np.float32), g["states"][0].astype(np.float64)))
    return out


def replay(task, actions: np.ndarray, state0: np.ndarray) -> dict:
    env = make_env(task)
    env.reset()
    obs = env.set_init_state(state0)
    saved = {"t": [], "agentview_image": [], "robot0_eye_in_hand_image": [], "robot0_eef_pos": [], "robot0_eef_quat": [],
             "robot0_gripper_qpos": [], "actions": []}
    success = False
    for step, a in enumerate(actions, start=1):
        if (step - 1) % EVERY == 0:
            saved["t"].append(step)
            for key in ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
                saved[key].append(np.array(obs[key]))
        saved["actions"].append(np.array(a, dtype=np.float32))
        obs, _, done, _ = env.step(a.tolist())
        if env.check_success():
            success = True
            break
    env.close()
    return {"success": success, "steps": step, **{k: np.stack(v) for k, v in saved.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default="0-89")
    p.add_argument("--per-task", type=int, default=3)
    a = p.parse_args()
    for t in parse_episodes(a.tasks):
        d = OUT / f"libero_90__{t}"
        if (d / "meta.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        task = load_task("libero_90", t)
        meta = {"task": t, "instruction": task.instruction, "demos": []}
        try:
            for i, (actions, s0) in enumerate(fetch(task.name, a.per_task)):
                r = replay(task, actions, s0)
                np.savez_compressed(d / f"demo_{i}.npz", instruction=task.instruction,
                                    **{k: v for k, v in r.items() if k != "steps"})
                meta["demos"].append({"demo": i, "success": bool(r["success"]), "steps": int(r["steps"]),
                                      "demo_length": int(len(actions))})
        except Exception as e:
            meta["error"] = f"{type(e).__name__}: {e}"
        (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        ok = sum(x["success"] for x in meta["demos"])
        print(f"libero_90 {t}: {ok}/{len(meta['demos'])} replays succeed  {meta.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()

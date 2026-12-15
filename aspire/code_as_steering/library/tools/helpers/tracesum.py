"""Per-episode summary of traced runs: grasp point, lift height, where the hand ended / released, success.
Usage: tracesum.py outputs/programs/<prog>/<suite>__<task> [...]"""
import glob, json, sys
import numpy as np


def summary(f):
    d = json.load(open(f))
    st = d["trace"]["steps"]
    eef = np.array([s["eef"] for s in st]); g = np.array([s["gripper"] for s in st]); t = np.array([s["t"] for s in st])
    held = (g > 0.0005) & (g < 0.03)
    out = {"ep": d["episode"], "ok": d["success"], "T": d["steps"]}
    if held.any():
        i = int(np.argmax(held)); out["grasp"] = eef[i].round(3).tolist(); out["t_grasp"] = int(t[i])
        out["zmax_after"] = round(float(eef[i:, 2].max() - eef[i, 2]), 3)
        j = i + int(np.argmax(~held[i:])) if (~held[i:]).any() else len(st) - 1
        out["drop_or_end"] = eef[j].round(3).tolist(); out["held_steps"] = int(t[j] - t[i])
    out["final"] = eef[-1].round(3).tolist()
    return out


if __name__ == "__main__":
    for dd in sys.argv[1:]:
        print(dd)
        for f in sorted(glob.glob(dd + "/episode_*.json"), key=lambda s: int(s.split("_")[-1].split(".")[0])):
            print("  ", summary(f))

"""ADAPTATION-ONLY data generator (not internal: it replaces actions): replay a demonstration's actions open-loop from another
initial state, then hand over to the VLA (+ optional adapter). Successful replays are new demonstrations of the task.
DEMO_PATH / ADAPTER_PATH ('' = none) / NOISE_STD are filled in when generated."""
import json
from pathlib import Path

import numpy as np
import torch

from harness import lora

DESCRIPTION = "demo replay (adaptation data generator)"
N_ACTION_STEPS = 10
DEMO = Path("DEMO_PATH")
AD = "ADAPTER_PATH"
NOISE = float("NOISE_STD")


def setup(ctx):
    ctx.memory["acts"] = np.load(DEMO)["actions"]
    ctx.memory["rng"] = np.random.default_rng()
    if AD:
        p = Path(AD)
        cfg = json.loads(p.with_suffix(".json").read_text())["cfg"]
        ad = lora.attach(ctx.policy, targets=tuple(cfg["targets"]), where=cfg["where"], rank=cfg["rank"], which=cfg.get("which"))
        for (_, _, m), (a, b) in zip(ad.slots, torch.load(p.with_suffix(".pt"))):
            m.A.data.copy_(a.to(m.A.device)); m.B.data.copy_(b.to(m.B.device))
        ctx.memory["adapters"] = [ad]


def on_step(t, obs, action, ctx):
    acts = ctx.memory["acts"]
    if t - 1 < len(acts):
        a = acts[t - 1].copy()
        if NOISE > 0:
            a[:6] += ctx.memory["rng"].normal(0, NOISE, 6) * np.array([0.3, 0.37, 0.41, 0.05, 0.06, 0.09])
        return a
    return None


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)

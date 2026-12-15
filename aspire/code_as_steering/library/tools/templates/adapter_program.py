"""Internal-only program: the frozen VLA + one LoRA adapter written by library/tools/adapters/compile.py (state + cfg json).
ADAPTER_PATH is replaced by the path without extension when the program is generated."""
import json
from pathlib import Path

import torch

from harness import lora

DESCRIPTION = "frozen VLA + compiled adapter (session 6)"
N_ACTION_STEPS = 10
AD = Path("ADAPTER_PATH")


def setup(ctx):
    cfg = json.loads(AD.with_suffix(".json").read_text())["cfg"]
    ad = lora.attach(ctx.policy, targets=tuple(cfg.get("targets", ("q_proj", "v_proj"))), where=cfg.get("where", "expert"),
                     rank=cfg.get("rank", 8), which=cfg.get("which"))
    st = torch.load(AD.with_suffix(".pt"))
    for (_, _, m), (a, b) in zip(ad.slots, st):
        m.A.data.copy_(a.to(m.A.device))
        m.B.data.copy_(b.to(m.B.device))
    ctx.memory["adapters"] = [ad]


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)

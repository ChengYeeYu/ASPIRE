"""Generated ROUTED ADAPTER program (session 7, adapt.py v9): the compiled LoRA ADAPTER_PATH (compile.py {'cfg'} or selfimit
format) is attached for the episode only if the VLA's own instruction x scene key of the first observation (tools/adapters/router.py)
matches the stored key (cos_lang >= TL and cos_scene >= TS); otherwise the frozen VLA runs. Weights/activations only."""
import json
from pathlib import Path

import torch

from harness import lora
from tools.adapters import router

AD = Path("ADAPTER_PATH")
KEY = torch.load("KEY_PATH")
N_ACTION_STEPS = 10
DESCRIPTION = "routed adapter (activation-keyed instruction x scene switch)"


def setup(ctx):
    ctx.memory["decided"] = False


def program(t, obs, internals, ctx):
    st = ctx.memory
    if not st["decided"]:
        st["decided"] = True
        cl, cs = router.match(router.key(ctx.policy, obs, ctx.instruction), KEY)
        on = cl >= KEY["TL"] and cs >= KEY["TS"]
        ctx.log("route", {"cos_lang": round(cl, 4), "cos_scene": round(cs, 4), "on": on})
        if on:
            meta = json.loads(AD.with_suffix(".json").read_text())
            cfg = meta.get("cfg", meta)
            ad = lora.attach(ctx.policy, targets=tuple(cfg.get("targets", ("q_proj", "v_proj"))), where=cfg.get("where", "expert"),
                             rank=cfg.get("rank", 8), which=cfg.get("which"))
            sd = torch.load(AD.with_suffix(".pt"))
            for (_, _, m), (a, b) in zip(ad.slots, sd):
                m.A.data.copy_(a.to(m.A.device)); m.B.data.copy_(b.to(m.B.device))
            st["adapters"] = [ad]
    return []


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)

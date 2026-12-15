"""Generated ROUTED-ADAPTER program (session 7): the one-demo adapter ADAPTER_PATH is attached for the episode only if the VLA's own
instruction-in-scene key (tools/adapters/router.py) of the first observation matches the stored key (cos_lang >= TL and cos_scene >= TS);
otherwise the episode runs on the frozen VLA. Weights/activations only."""
import json
from pathlib import Path

import torch

from harness import lora
from tools.adapters import router

AD = Path("ADAPTER_PATH")
KEY = torch.load("KEY_PATH")
N_ACTION_STEPS = 10
DESCRIPTION = "routed one-demo adapter (activation-keyed instruction x scene match)"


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
            ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
            lora.load(ad, AD.with_suffix(".pt"))
            st["adapters"] = [ad]
    return []


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)

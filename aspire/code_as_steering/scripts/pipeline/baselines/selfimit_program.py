"""Self-imitation baseline program: the frozen VLA plus a LoRA adapter trained on its own successes (no steering)."""
import json
from pathlib import Path

from harness import lora

DESCRIPTION = "self-imitation baseline: frozen VLA + adapter from its own successes"
N_ACTION_STEPS = 10
AD = Path("ADAPTER_PATH")


def setup(ctx):
    meta = json.loads(AD.with_suffix(".json").read_text())
    ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
    lora.load(ad, AD.with_suffix(".pt"))
    ctx.memory["adapters"] = [ad]


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)

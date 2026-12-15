"""SELF-DISTILLED internal controller (E50/E51): a rank-8 LoRA adapter on the action expert's q/v projections, trained (300 steps,
~25 s) on 6 self-generated successes of dest_swap_kb (the purely internal knob controller) on spatial_swap 2, development
episodes 0-9. The program only attaches the adapter: no tracking, no lever, original instruction; the VLA alone goes to the
moved plate. Dev (unseen eps 10-19): 9/10 (teacher kb 4/10 on the same eps, frozen 0/10)."""
import json
from pathlib import Path

from steer import lora

DESCRIPTION = "VLA + LoRA adapter self-distilled from 6 dest_swap_kb successes (spatial_swap 2)"
N_ACTION_STEPS = 10
NAME = "kbdistil_swap2_expert"
AD = Path(__file__).resolve().parents[1] / "weights" / "adapters"


def setup(ctx):
    meta = json.loads((AD / f"{NAME}.json").read_text())
    ads = [lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])]
    lora.load(ads[0], AD / f"{NAME}.pt")
    ctx.memory["adapters"] = ads
    ctx.log("adapter", {"name": NAME})


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)

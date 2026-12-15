"""COMPOSITION OF TWO GENERAL ENTRIES on an unseen combination (paper target 3, session 4): a swapped layout (*_swap T) given the
PARAPHRASED instruction of the same task (spatial_lan T, tools/language/assets/lan_instructions.json). Entries combined, both task-free:
  language: canon_v16 rewrite (general rule, twin excluded)
  layout:   place_bank2 (retrieval from the policy's own activations: known adapter / phase-gated place memory + lever)
On spatial_swap 8 neither the layout (no entry trained on it) nor the paraphrase x layout pairing was ever used.
MODE: para (paraphrase only), bank (paraphrase + bank), canon (rewrite only), canon_bank (rewrite + bank)."""
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent
MODE = os.environ.get("MODE", "canon_bank")
DESCRIPTION = f"composition: paraphrase x swapped layout with canon_v16 + place_bank2, mode {MODE}"
N_ACTION_STEPS = 10
def _mod(name):
    s = importlib.util.spec_from_file_location(f"{name}_cb", HERE / f"{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
V = _mod("canon_v16")
B = _mod(os.environ.get("BANK", "place_bank2")) if MODE.endswith("bank") else None


def setup(ctx):
    base = ctx.task.suite.replace("_swap", "")
    para = json.loads((LIB / "tools" / "language" / "assets" / "lan_instructions.json").read_text())[base + "_lan"][ctx.task.task_id]
    ctx.instruction = para
    if MODE.startswith("canon"):
        ctx.instruction = V.rewrite(para, (base, ctx.task.task_id), ctx.log)
    ctx.log("instruction", {"paraphrase": para, "given": ctx.instruction, "mode": MODE})
    if B:
        B.setup(ctx)


def program(t, obs, internals, ctx):
    return B.program(t, obs, internals, ctx) if B else []


def on_step(t, obs, action, ctx):
    return B.on_step(t, obs, action, ctx) if B else None


def on_end(result, ctx):
    if B:
        B.on_end(result, ctx)

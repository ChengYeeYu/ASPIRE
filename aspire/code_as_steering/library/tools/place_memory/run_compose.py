"""Composition of two general entries on an unseen combination: a swapped layout (*_swap T) given the PARAPHRASED instruction of
the same task (<suite>_lan T, tools/language/assets/lan_instructions.json). Both entries are task-free:
  language: tools/language/run_canon.py rewrite (twin excluded)
  layout:   tools/place_memory/run_place_bank.py (retrieval from the policy's own activations)
Flattened from compose_lan_bank + compose_lan_bank8 (old versions: experiments/2026-10-31_s4_place-memory/programs/).
COMPOSE_MODE: para (paraphrase only), bank (paraphrase + bank), canon (rewrite only), canon_bank (rewrite + bank, default)."""
import json
import os
from pathlib import Path

from tools.language import run_canon
from tools.place_memory import run_place_bank as bank

LIB = Path(__file__).resolve().parents[2]
MODE = os.environ.get("COMPOSE_MODE", "canon_bank")
DESCRIPTION = f"composition: paraphrase x swapped layout with run_canon + run_place_bank, mode {MODE}"
N_ACTION_STEPS = 10
B = bank if MODE.endswith("bank") else None


def setup(ctx):
    base = ctx.task.suite.replace("_swap", "")
    para = json.loads((LIB / "tools" / "language" / "assets" / "lan_instructions.json").read_text())[base + "_lan"][ctx.task.task_id]
    ctx.instruction = para
    if MODE.startswith("canon"):
        ctx.instruction = run_canon.rewrite(para, (base, ctx.task.task_id), ctx.log)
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

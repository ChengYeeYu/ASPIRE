"""Library entry point for a new perturbed task: dispatch by suite (v2, session 4: swap adapters chosen by RETRIEVAL, no task-id
registry; the old dispatcher is auto_v1_registry.py).
- *_lan  -> canon_v16 (v15 + dialect deletion of out-of-dialect "top of"; English normalisation + canon v7 rewrite + frame-fill
           fallback + dialect completions). Precompute the rewrites first: library/tools/precompute_canon.py <suite>.
- *_swap -> place_bank8 (= place_bank7 + counterfactual reach for memory C + pmB3) decides from the first frame, from the policy's own activations only (scene gate E83, plate location
           E73b, known layout E75, plate search E76): a known layout -> its self-distilled adapter; a new layout whose plate stands
           at a stored spot (A: swaps 0/2/4/5/8; B: swaps 7/9, self-distilled pmB2) -> that spot's place-memory adapter, after the
           lift (E72), + feedback lever toward the found plate. If the bank has nothing (unknown scene, plate at the trained
           spot) -> carry_handback4 (program-carry hybrid; needs library/references/<trained suite>__<task>.npz), else the frozen VLA.
- other  -> frozen VLA."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "data" / "references"
DESCRIPTION = "dispatcher v2: canon_v16 for *_lan; *_swap: retrieval-based place bank (place_bank8), else carry_handback4"
import sys as _sys
_suite = _sys.argv[_sys.argv.index("--suite") + 1] if "--suite" in _sys.argv else ""
N_ACTION_STEPS = 10 if _suite.endswith("_swap") else None     # read by run_program at import (swap entries replan every 10)
_mods = {}


def _load(name):
    if name not in _mods:
        spec = importlib.util.spec_from_file_location(f"auto_{name}", HERE / f"{name}.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); _mods[name] = m
    return _mods[name]


def setup(ctx):
    s = ctx.task.suite
    name = "canon_v16" if s.endswith("_lan") else ("place_bank8" if s.endswith("_swap") else None)
    ctx.memory["auto"] = name; ctx.log("auto", name)
    if name:
        _load(name).setup(ctx)


def program(t, obs, internals, ctx):
    m = ctx.memory.get("auto")
    if m == "place_bank8" and not ctx.memory.get("decided"):
        out = _load(m).program(t, obs, internals, ctx)
        if ctx.memory.get("adapter"):            # the bank took the episode (adapter path); lever-only is not used here
            return out
        # the bank has nothing for this scene: hand over to the hybrid (fresh memory; the bank's hooks stay inert: vec None,
        # no adapter in use) or stay with the frozen VLA
        fb = "carry_handback4" if (REF / f"{ctx.task.suite[:-5]}__{ctx.task.task_id}.npz").exists() else None
        ctx.log("auto_fallback", fb)
        bank = ctx.memory
        ctx.memory = {"auto": fb, "bank_state": bank}
        if fb:
            _load(fb).setup(ctx)
            return _load(fb).program(t, obs, internals, ctx)
        return []
    return _load(m).program(t, obs, internals, ctx) if m and hasattr(_load(m), "program") else []


def on_step(t, obs, action, ctx):
    m = ctx.memory.get("auto")
    return _load(m).on_step(t, obs, action, ctx) if m and hasattr(_load(m), "on_step") else None


def on_end(result, ctx):
    m = ctx.memory.get("auto")
    if m and hasattr(_load(m), "on_end"):
        _load(m).on_end(result, ctx)
    if "bank_state" in ctx.memory:               # close the bank's adapter slots after a fallback
        ctx.memory = ctx.memory["bank_state"]
        _load("place_bank8").on_end(result, ctx)

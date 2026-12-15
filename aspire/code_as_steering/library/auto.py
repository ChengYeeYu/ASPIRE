"""Library entry point for a new perturbed task: dispatch by suite. No task id is read.
- *_lan  -> tools/language/run_canon.py (normalise -> canon rewrite -> frame-fill fallback -> dialect completions -> deletion
           rule). Precompute the rewrites first: tools/language/precompute_canon.py <suite>.
- *_swap -> tools/place_memory/run_place_bank.py decides from the first frame, from the policy's own activations only: a known
           layout -> its self-distilled adapter; a new layout whose plate stands at a stored spot -> that spot's place-memory
           adapter after the lift + feedback lever toward the found plate. If the bank has nothing -> 
           tools/perception/run_carry_handback.py (needs tools/perception/assets/references/<trained suite>__<task>.npz),
           else the frozen VLA.
- other  -> frozen VLA.
Old dispatcher versions: experiments/*/programs/."""
import importlib
import sys
from pathlib import Path

LIB = Path(__file__).resolve().parent
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))
REF = LIB / "tools" / "perception" / "assets" / "references"
DESCRIPTION = "dispatcher: run_canon for *_lan; *_swap: run_place_bank, else run_carry_handback"
_suite = sys.argv[sys.argv.index("--suite") + 1] if "--suite" in sys.argv else ""
N_ACTION_STEPS = 10 if _suite.endswith("_swap") else None     # read by run_program at import (swap entries replan every 10)
MODULES = {"canon": "tools.language.run_canon", "bank": "tools.place_memory.run_place_bank",
           "carry": "tools.perception.run_carry_handback"}


def _load(name):
    return importlib.import_module(MODULES[name])


def setup(ctx):
    s = ctx.task.suite
    name = "canon" if s.endswith("_lan") else ("bank" if s.endswith("_swap") else None)
    ctx.memory["auto"] = name; ctx.log("auto", name)
    if name:
        _load(name).setup(ctx)


def program(t, obs, internals, ctx):
    m = ctx.memory.get("auto")
    if m == "bank" and not ctx.memory.get("decided"):
        out = _load(m).program(t, obs, internals, ctx)
        if ctx.memory.get("adapter"):            # the bank took the episode (adapter path); lever-only is not used here
            return out
        # the bank has nothing for this scene: hand over to the hybrid (fresh memory; the bank's hooks stay inert: vec None,
        # no adapter in use) or stay with the frozen VLA
        fb = "carry" if (REF / f"{ctx.task.suite[:-5]}__{ctx.task.task_id}.npz").exists() else None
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
        _load("bank").on_end(result, ctx)

"""DEDICATED TASK PATH entry (session 7, target 3; E125b): one demonstration -> appended units in expert L3/L7/L11 (2k = 8 per
layer) whose gates detect the new task (closed form) and whose writes are fitted to the demo with a protect loss; old tasks are
untouched where the gates stay off. 0 simulator episodes. Compare with --entry demolora / demolora_b (LoRA, ~150-320k numbers)."""
from __future__ import annotations

import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parents[2]
PY = str(LIB.parent / ".venv" / "bin" / "python")
LAYERS, K, LAM = "3,7,11", 4, 1.0


def adapt(env):
    demos = list(env.demos)
    if not demos:
        return "none"
    out = env.workdir / "taskpath"
    r = subprocess.run([PY, str(LIB / "tools" / "weight_programs" / "compile_taskpath.py"), "--out", str(out), "--instr", env.instruction,
                        "--layers", LAYERS, "--k", str(K), "--lam", str(LAM)] + [str(d) for d in demos],
                       cwd=LIB.parent, capture_output=True, text=True)
    env.log(r.stdout[-600:])
    if r.returncode != 0:
        env.log(f"taskpath failed: {r.stderr[-600:]}")
        return "none"
    return str(out) + "_program.py"

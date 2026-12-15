"""ROUTED ONE-DEMO ADAPTER (session 7; operator note: a LoRA attached only when the instruction/scene matches is one of our tools):
the demolora_b adapter (rank 8 expert q/v, shuffled batch 4, lr 1e-3) is attached for an episode only when the VLA's own
instruction x scene key (VLM layer 2 language tokens + agentview tokens, tools/adapters/router.py) matches the demo's, with a threshold
set against the most similar library instructions. Goal: one-demo LoRA success on the new task, frozen behaviour elsewhere."""
from __future__ import annotations

import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parents[2]
HERE = LIB.parent
PY = str(HERE / ".venv" / "bin" / "python")


def adapt(env):
    demos = list(env.demos)
    if not demos:
        return "none"
    w = env.workdir
    r = subprocess.run([PY, str(HERE / "scripts" / "pipeline" / "baselines" / "selfimit_train.py"), "--files", *demos, "--out", str(w / "adapter"),
                        "--accum", "4", "--lr", "1e-3"], cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        env.log(f"training failed: {r.stderr[-300:]}"); return "none"
    r = subprocess.run([PY, str(LIB / "tools" / "adapters" / "compile_route_key.py"), "--out", str(w / "route_key.pt"), "--instr", env.instruction,
                        *demos], cwd=HERE, capture_output=True, text=True)
    env.log(r.stdout[-800:])
    if r.returncode != 0:
        env.log(f"key failed: {r.stderr[-300:]}"); return "none"
    prog = w / "routed_program.py"
    prog.write_text((LIB / "tools" / "templates" / "routed_program.py").read_text()
                    .replace("ADAPTER_PATH", str(w / "adapter")).replace("KEY_PATH", str(w / "route_key.pt")))
    return str(prog)

#!/usr/bin/env python3
"""Compile a one-demo task into a DEDICATED TASK PATH (tools/weight_programs/taskpath.py; E125b): closed-form gates at expert layers Ls detect the
instruction in its scene (negatives: the demo's frames under the most similar library instructions, library task frames, old-task
frames), k (up, write) pairs per layer fitted to the demo through the gates with a protect loss (frozen chunks on hard negatives
and old tasks). Writes <out>_L<l>.pt circuits and <out>_program.py.
  compile_taskpath.py --out <prefix> --instr "..." [--layers 3,7,11] [--k 4] [--lam 1] demo.npz ..."""
import argparse, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(HERE), str(HERE / "library")]
import torch  # noqa: E402
from library.tools.wspace import load  # noqa: E402
from steer.lab import Lab  # noqa: E402
from tools.weight_programs.taskpath import TaskPath  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+"); p.add_argument("--out", required=True); p.add_argument("--instr", required=True)
p.add_argument("--layers", default="3,7,11"); p.add_argument("--k", type=int, default=4); p.add_argument("--lam", type=float, default=1.0)
p.add_argument("--steps", type=int, default=200)
a = p.parse_args()
Ls = [int(x) for x in a.layers.split(",")]
tag = "_".join(map(str, Ls))
bank = torch.load(HERE / "library" / "tools" / "weight_programs" / "assets" / f"taskpath_bank_L{tag}.pt")
oldb = torch.load(HERE / "library" / "tools" / "weight_programs" / "assets" / f"taskpath_oldbank_L{tag}.pt")
bank = {"X": {L: torch.cat([bank["X"][L], oldb["X"][L]]) for L in Ls}, "instr": bank["instr"] + oldb["instr"]}
OLD = [HERE / f"outputs/programs/none/libero_spatial__{k}/episode_0.npz" for k in range(1, 10)] + \
      [HERE / f"outputs/programs/none/libero_goal__{k}/episode_0.npz" for k in (1, 4, 6, 8, 9)]
old_eps = [Lab.load(f) for f in OLD]
policy, lab = load()
eps = []
for f in a.files:
    e = Lab.load(f); e.instruction = a.instr; eps.append(e)
tp = TaskPath(policy, Ls, k=a.k).detect(lab, eps, a.instr, bank)
pairs = [(eps[0].obs(i), h) for i in range(0, len(eps[0]), 2) for h in tp.hard[:4]] + \
        [(e.obs(min(int(fr * len(e)), len(e) - 1)), e.instruction) for e in old_eps for fr in (0.1, 0.5, 0.8)]
tp.fit(eps, steps=a.steps, protect=tp.protect_examples(lab, pairs), lam=a.lam)
paths = []
for C in tp.circuits():
    f = Path(f"{a.out}_L{C.layer}.pt"); C.save(f, instr=a.instr, gate_info=tp.info.get(C.layer)); paths.append(str(f.resolve()))
tpl = (HERE / "library" / "programs" / "templates" / "circuit_program.py").read_text()
Path(a.out + "_program.py").write_text(tpl.replace("CIRCUIT_LIST", repr(paths)).replace("CIRCUIT_PATHS", ", ".join(paths)))
print("saved", a.out, tp.n_params())

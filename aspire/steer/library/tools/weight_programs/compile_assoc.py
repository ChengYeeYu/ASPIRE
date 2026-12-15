#!/usr/bin/env python3
"""Program a task into the weights as instruction -> value associations (E112, tools/weight_programs/wprog.py) from demonstrations.

  compile_assoc.py --out <path without extension> --instr "..." [--mode all|lang|mix] [--steps 200] [--lr 1e-2]
                   [--layers 1,3,...] [--u <predicted values .pt>] f1.npz ...
Key: closed form from the instruction's own word values (one forward pass); value: fitted on the files (or given with --u, then
no file is needed: zero-shot). Writes <out>.pt (edit spec) and <out>_program.py (programs/templates/edit_program.py)."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(HERE), str(HERE / "library")]
import torch  # noqa: E402

from library.tools.wspace import load  # noqa: E402
from steer.lab import Lab  # noqa: E402
from tools.weight_programs.wprog import ODD, Assoc, Vec, kbar_of, key_for, save_edit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("files", nargs="*")
p.add_argument("--out", required=True)
p.add_argument("--instr", required=True)
p.add_argument("--mode", default="all")
p.add_argument("--steps", type=int, default=200)
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--layers")
p.add_argument("--u")
p.add_argument("--kind", default="assoc", help="assoc | vec (keyless residual vectors at --vlayers, E116)")
p.add_argument("--vlayers", default="7")
p.add_argument("--obs", help="npz whose first observation is used for the key when no file is given")
a = p.parse_args()
Ls = [int(x) for x in a.layers.split(",")] if a.layers else ODD
policy, lab = load()
keys = torch.load(HERE / "library" / "tools" / "weight_programs" / "assets" / "keys_l90.pt")
eps = []
for f in a.files:
    e = Lab.load(f)
    e.instruction = a.instr
    eps.append(e)
if a.kind == "vec":
    v = Vec(policy, [int(x) for x in a.vlayers.split(",")]).fit(eps, steps=a.steps, lr=a.lr)
    torch.save({"v": {L: x.detach().cpu() for L, x in v.v.items()}, "instr": a.instr, "files": a.files}, a.out + ".pt")
    tpl = (HERE / "library" / "programs" / "templates" / "vec_program.py").read_text()
    Path(a.out + "_program.py").write_text(tpl.replace("VEC_PATH", str(Path(a.out + ".pt").resolve())))
    print("saved", a.out)
    raise SystemExit(0)
o = (eps[0] if eps else Lab.load(a.obs)).obs(0)
k = key_for(keys, kbar_of(policy, lab, o, a.instr, Ls), mode=a.mode)
asc = Assoc(policy, k, torch.load(a.u) if a.u else None)
if not a.u:
    asc.fit(eps, steps=a.steps, lr=a.lr)
save_edit(asc, a.out + ".pt", instr=a.instr, mode=a.mode, files=a.files)
tpl = (HERE / "library" / "programs" / "templates" / "edit_program.py").read_text()
Path(a.out + "_program.py").write_text(tpl.replace("EDIT_PATH", str(Path(a.out + ".pt").resolve())))
print("saved", a.out)

#!/usr/bin/env python3
"""Compile episodes (demonstrations and/or successful rollouts) into a LoRA adapter + an internal-only program.

  compile.py --out <path without extension> [--instr "..."] [--rank 8] [--targets q_proj,v_proj] [--which 1,3,5]
             [--steps 300] [--accum 1] [--lr 1e-4] [--init <adapter>] f1.npz f2.npz ...

--accum 1 = the baseline recipe (lora.train order, batch 1); --accum > 1 = shuffled, batched, cosine lr (wspace.fit_mt).
Writes <out>.pt (list of (A, B)), <out>.json ({"cfg", ...}) and <out>_program.py (programs/templates/adapter_program.py)."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(HERE)]
import torch  # noqa: E402

from library.tools.wspace import fit, fit_mt, load  # noqa: E402
from steer.lab import Lab  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--instr")
p.add_argument("--rank", type=int, default=8)
p.add_argument("--targets", default="q_proj,v_proj")
p.add_argument("--where", default="expert")
p.add_argument("--which")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--accum", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--init")
a = p.parse_args()
cfg = {"rank": a.rank, "targets": a.targets.split(","), "where": a.where,
       "which": [int(x) for x in a.which.split(",")] if a.which else None}
policy, _ = load()
eps = []
for f in a.files:
    e = Lab.load(f)
    if a.instr:
        e.instruction = a.instr
    eps.append(e)
init = torch.load(a.init) if a.init else None
if a.accum > 1:
    st = fit_mt(policy, eps, steps=a.steps, lr=a.lr, accum=a.accum, init=init, **cfg)
else:
    st = fit(policy, eps, steps=a.steps, lr=a.lr, init=init, **cfg)
torch.save(st, a.out + ".pt")
json.dump({"cfg": cfg, "steps": a.steps, "accum": a.accum, "lr": a.lr, "files": a.files, "instr": a.instr, "init": a.init},
          open(a.out + ".json", "w"), indent=1)
tpl = (HERE / "library" / "programs" / "templates" / "adapter_program.py").read_text()
Path(a.out + "_program.py").write_text(tpl.replace("ADAPTER_PATH", str(Path(a.out).resolve())))
print("saved", a.out)

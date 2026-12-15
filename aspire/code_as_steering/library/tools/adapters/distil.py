#!/usr/bin/env python3
"""Distil successful episodes into a LoRA adapter (session 5, used by library/adapt.py).

  distil.py --out <path without extension> [--instr "label"] [--steps 300] [--init <adapter>] ep1.npz ep2.npz ...

file.npz::label relabels that file only (pooled adapters over several tasks).
--instr relabels every chunk with this instruction (e.g. the NEW task's instruction for episodes produced under a retrieved
skill's wording: the adapter then maps the new words to the behaviour). Default: the instruction stored in each npz.
--init starts from an existing adapter (continual learning: a library adapter refined on the new task's successes).
Recipe as the library's self-distilled adapters: rank 8 on the action expert's q/v projections, lr 1e-4."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(HERE)]
import torch  # noqa: E402

from harness import lora  # noqa: E402
from harness.lab import Lab  # noqa: E402
from harness.rollout import Policy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--instr")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--rank", type=int, default=8)
p.add_argument("--where", default="expert")
p.add_argument("--init")
a = p.parse_args()
policy = Policy()
eps = []
for f in a.files:                                    # "file.npz::label" relabels one file (pooled adapters)
    path, _, label = f.partition("::")
    e = Lab.load(path)
    if label or a.instr:
        e.instruction = label or a.instr
    eps.append(e)
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where=a.where, rank=a.rank)
if a.init:
    lora.load(ad, Path(a.init).with_suffix(".pt"))
torch.manual_seed(0)
losses = lora.train(policy, ad, eps, steps=a.steps, lr=1e-4, log_every=max(a.steps // 4, 1))
lora.save(ad, a.out + ".pt")
json.dump({"where": a.where, "rank": a.rank, "targets": ["q_proj", "v_proj"], "steps": a.steps, "n_episodes": len(eps),
           "n_chunks": sum(len(e) for e in eps), "instr": a.instr, "init": a.init, "files": a.files,
           "final_loss": sum(losses[-20:]) / max(len(losses[-20:]), 1)}, open(a.out + ".json", "w"), indent=1)
print("saved", a.out)

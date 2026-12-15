#!/usr/bin/env python3
"""Self-imitation / demonstration baseline (no steering): train a LoRA adapter on successful episodes (the frozen VLA's own,
or replayed demonstrations with --files).
Same recipe as the library's self-distilled adapters: rank 8 on the action expert's q/v projections, 300 steps, lr 1e-4.

  selfimit_train.py --obs <run folder with episode_<n>.npz> --episodes 3,7 --out <path without extension>
"""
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
p.add_argument("--obs", help="run folder with episode_<n>.npz")
p.add_argument("--episodes", help="episode numbers in --obs")
p.add_argument("--files", nargs="*", default=[], help="episode files (e.g. replayed demonstrations)")
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--accum", type=int, default=1, help="1 = plain recipe (fixed order, batch 1); >1 = shuffled, batched, cosine")
p.add_argument("--lr", type=float, default=1e-4)
a = p.parse_args()
policy = Policy()
lab = Lab(policy)
paths = [str(Path(a.obs) / f"episode_{e}.npz") for e in map(int, a.episodes.split(","))] if a.episodes else []
eps = [lab.load(f) for f in paths + a.files]
eps = [e for e in eps if e.success]
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
torch.manual_seed(0)
if a.accum <= 1:
    losses = lora.train(policy, ad, eps, steps=a.steps, lr=a.lr, log_every=max(a.steps // 4, 1))
else:                                       # better recipe (session 6, E110): shuffled examples, batch a.accum, cosine lr
    import math
    data = list(lora.examples(policy, eps))
    vla = policy.policy
    for prm in vla.parameters():
        prm.requires_grad_(False)
    params = list(ad.parameters())
    for prm in params:
        prm.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr)
    warm = 50
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1.0))))
    g = torch.Generator().manual_seed(0)
    losses = []
    vla.train()
    try:
        for step in range(a.steps):
            tot = 0.0
            for i in torch.randint(len(data), (a.accum,), generator=g).tolist():
                loss, _ = vla.forward(policy.pre(dict(data[i])))
                (loss / a.accum).backward()
                tot += float(loss) / a.accum
            opt.step(); opt.zero_grad(); sched.step()
            losses.append(tot)
    finally:
        vla.eval()
        for prm in params:
            prm.requires_grad_(False)
lora.save(ad, a.out + ".pt")
json.dump({"where": "expert", "rank": 8, "targets": ["q_proj", "v_proj"], "steps": a.steps, "accum": a.accum, "lr": a.lr, "n_success_episodes": len(eps),
           "n_chunks": sum(len(e) for e in eps), "final_loss": sum(losses[-20:]) / max(len(losses[-20:]), 1)},
          open(a.out + ".json", "w"), indent=1)
print("saved", a.out)

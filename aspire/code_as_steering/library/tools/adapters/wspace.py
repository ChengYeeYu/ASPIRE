"""Weight-space tools for session 6 (meta-learning in weight space): demo loading, adapter training with options
(init from a prior, frozen subsets, few layers), offline scoring of an adapter on held-out demonstrations.

    from library.tools.wspace import *
    policy, lab = load()
    eps = demos("libero_90", 9, [0])
    st = fit(policy, eps, rank=8, steps=300)            # -> list of (A, B) cpu tensors (same format as lora.save)
    print(score(policy, lab, demos("libero_90", 9, [1, 2]), st))   # chunk error vs the demo actions

The offline score: mean |predicted - executed| over the first `h` actions of every saved chunk start of the episodes,
normalised per action dim by the dataset std (the policy's own normaliser), fixed noise seed. Frozen = state None.
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(HERE)]
from harness import lora  # noqa: E402
from harness.lab import Lab  # noqa: E402

SPLIT = json.loads((HERE / "outputs" / "meta" / "split.json").read_text())
L90 = [t for t in SPLIT["meta_train"] if t["suite"] == "libero_90"]
SCENE = {t["task"]: t["scene"] for t in L90}
INSTR = {t["task"]: t["instruction"] for t in L90}


def load(n_action_steps: int = 10):
    from harness.rollout import Policy
    policy = Policy(n_action_steps=n_action_steps)
    return policy, Lab(policy)


def demo_files(suite: str, task: int) -> list[str]:
    d = HERE / "outputs" / "demos" / f"{suite}__{task}"
    if not (d / "meta.json").exists():
        return []
    meta = json.loads((d / "meta.json").read_text())
    return [str(d / f"demo_{x['demo']}.npz") for x in meta["demos"] if x["success"]]


def demos(suite: str, task: int, which=None):
    f = demo_files(suite, task)
    if which is not None:
        f = [f[i] for i in which if i < len(f)]
    return [Lab.load(x) for x in f]


def attach(policy, cfg: dict):
    return lora.attach(policy, targets=tuple(cfg.get("targets", ("q_proj", "v_proj"))), where=cfg.get("where", "expert"),
                       rank=cfg.get("rank", 8), which=cfg.get("which"))


def get_state(ad):
    return [(m.A.detach().cpu().clone(), m.B.detach().cpu().clone()) for _, _, m in ad.slots]


def set_state(ad, st):
    for (_, _, m), (a, b) in zip(ad.slots, st):
        m.A.data.copy_(a.to(m.A.device))
        m.B.data.copy_(b.to(m.B.device))


@contextmanager
def attached(policy, cfg: dict, st=None):
    ad = attach(policy, cfg)
    if st is not None:
        set_state(ad, st)
    try:
        yield ad
    finally:
        lora.detach(policy, ad)


def fit(policy, eps, steps: int = 300, lr: float = 1e-4, init=None, seed: int = 0, train_A: bool = True, **cfg):
    """Train a LoRA on the episodes (flow-matching loss, batch 1, the baseline recipe by default); returns its state."""
    with attached(policy, cfg, init) as ad:
        if not train_A:
            for _, _, m in ad.slots:
                m.A.requires_grad_(False)
        torch.manual_seed(seed)
        if not train_A:
            orig = ad.parameters
            ad.parameters = lambda: (m.B for _, _, m in ad.slots)
        lora.train(policy, ad, eps, steps=steps, lr=lr, log_every=0)
        return get_state(ad)


@torch.no_grad()
def score(policy, lab, eps, st=None, cfg: dict | None = None, h: int = 10, seed: int = 0, per_chunk: bool = False):
    """Mean abs error between predicted and executed actions (first h steps), dims scaled by the demo-action std."""
    cfg = cfg or {}
    errs = []
    ctx = attached(policy, cfg, st) if st is not None else _null()
    with ctx:
        for ep in eps:
            for i in range(len(ep)):
                a = ep.actions(i, h)
                if len(a) == 0:
                    continue
                p = lab.chunk(ep.obs(i), ep.instruction, seed)[: len(a)]
                errs.append(np.abs(p - a) / ACT_SCALE)
    e = [x.mean() for x in errs]
    return e if per_chunk else float(np.mean(e))


# per-dimension scale of LIBERO actions (std of the replayed demos, computed once by scale.py below; fallback ones)
ACT_SCALE = np.array([0.30, 0.365, 0.41, 0.05, 0.058, 0.091, 1.0], dtype=np.float32)


@contextmanager
def _null():
    yield None


def flat(st) -> torch.Tensor:
    """Adapter state -> the per-slot dense delta B @ A flattened (scale alpha/r not applied)."""
    return torch.cat([(b @ a).flatten() for a, b in st])


def deltas(st) -> list[torch.Tensor]:
    return [b.float() @ a.float() for a, b in st]


def fit_mt(policy, eps, steps: int = 2000, lr: float = 1e-4, accum: int = 8, init=None, seed: int = 0, warm: int = 50,
           log_every: int = 0, examples=None, **cfg):
    """Multi-task LoRA fit: SHUFFLED examples, gradient accumulation (effective batch `accum`), cosine lr. lora.train walks
    the examples in a fixed order with batch 1, which is fine for one task but forgets earlier tasks on many (E103)."""
    data = examples if examples is not None else list(lora.examples(policy, eps))
    vla = policy.policy
    for p in vla.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    with attached(policy, cfg, init) as ad:
        params = list(ad.parameters())
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=lr)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s / steps, 1.0))))
        torch.manual_seed(seed)
        vla.train()
        losses = []
        try:
            for step in range(steps):
                idx = torch.randint(len(data), (accum,), generator=g).tolist()
                tot = 0.0
                for i in idx:
                    loss, _ = vla.forward(policy.pre(dict(data[i])))
                    (loss / accum).backward()
                    tot += float(loss) / accum
                opt.step(); opt.zero_grad(); sched.step()
                losses.append(tot)
                if log_every and (step + 1) % log_every == 0:
                    print(f'step {step + 1} loss {np.mean(losses[-log_every:]):.4f}', flush=True)
        finally:
            vla.eval()
            for p in params:
                p.requires_grad_(False)
        return get_state(ad)

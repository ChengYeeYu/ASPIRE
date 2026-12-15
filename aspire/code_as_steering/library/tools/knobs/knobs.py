"""Closed-form action knobs inside the action expert (E40, E42, E49): the chunk features below are linear, shared functions of an
additive vector at an expert layer's MLP output (all action tokens); P = pinv(mean feature Jacobian) turns a wanted feature
change into the vector. Knobs compose additively with LoRA adapters (E45).

    from tools.knobs import knobs
    K = knobs.load("transport", 0)                       # library/tools/directions/assets/knobs_transport_L0.pt (E42)
    v = knobs.vector(K, x=0.03, y=-0.15, grip=0)          # 720-d vector: move the endpoint, hold the other 6 features
    knobs.install(ctx, K["layer"], lambda: ctx.memory["vec"])  # in setup(ctx): adds whatever ctx.memory["vec"] holds
    a = knobs.predict(ctx, obs)                           # the VLA's own (50, 7) chunk for this obs (one extra forward pass)
    knobs.features(a)                                     # dict of the 8 E42 features of a chunk (numpy)
    K2 = knobs.build(lab, items, layer=0, feats="early")  # new knobs from your own observations (items = [(obs, instr)])

Feature sets: "e42" = endpoint x, y, z (50 steps, clipped, 0.0095 m per unit per step), rotation rx, ry, rz (sum of the first
10 steps), grip (mean of the first 10), speed (|mean translation| of the first 10); "early" = x10, y10, z10 (displacement over
the first 10 steps), rx, ry, rz, grip. Stored knobs: knobs_{reach,transport,prerelease}_L{0,4,8}.pt (e42),
early_{transport,reach}_L0.pt (early)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

DIR = Path(__file__).resolve().parent / "assets"
STEP = 0.0095
E42 = ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"]
EARLY = ["x10", "y10", "z10", "rx", "ry", "rz", "grip"]


def load(phase: str = "transport", layer: int = 0, kind: str = "knobs") -> dict:
    """kind 'knobs' -> knobs_<phase>_L<layer>.pt (E42); kind 'early' -> early_<phase>_L<layer>.pt (E49)."""
    f = torch.load(DIR / f"{kind}_{phase}_L{layer}.pt")
    f["P"] = f["P"].float()
    f.setdefault("features", E42 if kind == "knobs" else EARLY)
    return f


def vector(K: dict, **cmd) -> torch.Tensor:
    """Additive vector for the wanted feature changes (unnamed features are held at zero change)."""
    c = torch.zeros(K["P"].shape[1])
    for name, val in cmd.items():
        c[K["features"].index(name)] = float(val)
    return K["P"] @ c


def install(ctx, layer: int, get_vec) -> None:
    """Hook expert layer `layer`'s MLP output: adds get_vec() (None = nothing) to every action token, every flow step."""
    def hook(m, inp, out):
        v = get_vec()
        return None if v is None else out + v.to(out.device, out.dtype)
    ctx.hook(ctx.expert_layers[layer].mlp, hook)


@torch.no_grad()
def predict(ctx, obs) -> np.ndarray:
    """The VLA's predicted (50, 7) unnormalised chunk for obs with whatever hooks are active now (one extra forward pass;
    does not touch the action queue). Set your lever to None first to get the natural chunk."""
    p = ctx.policy
    a = p.policy.predict_action_chunk(p.pre(p.batch(obs, ctx.instruction)))
    return np.stack([p.post(a[:, i]).squeeze(0).float().cpu().numpy() for i in range(a.shape[1])])


def features(a: np.ndarray) -> dict:
    """E42 + early features of an unnormalised (50, 7) chunk."""
    t = np.clip(a[:, :3], -1, 1) * STEP
    end, d10 = t.sum(0), t[:10].sum(0)
    rot = a[:10, 3:6].sum(0)
    return {"x": end[0], "y": end[1], "z": end[2], "rx": rot[0], "ry": rot[1], "rz": rot[2], "grip": a[:10, 6].mean(),
            "speed": float(np.linalg.norm(a[:10, :3].mean(0))), "x10": d10[0], "y10": d10[1], "z10": d10[2],
            "release_at": int(np.argmax(a[:, 6] < 0)) if (a[:, 6] < 0).any() else 50}


def _torch_feats(a, kind):
    end = a[..., :3].clamp(-1, 1).sum(1) * STEP
    rot = a[:, :10, 3:6].sum(1)
    grip = a[:, :10, 6].mean(1, keepdim=True)
    if kind == "early":
        return torch.cat([a[:, :10, :3].clamp(-1, 1).sum(1) * STEP, rot, grip], 1)
    speed = a[:, :10, :3].mean(1).norm(dim=1, keepdim=True)
    return torch.cat([end, rot, grip, speed], 1)


def build(lab, items, layer: int = 0, feats: str = "e42", batch: int = 16) -> dict:
    """New closed-form knobs from your own observations: J = d features / d v per obs (v added at expert `layer` MLP output),
    P = pinv(mean J). items = [(obs, instruction)]. Returns {"P", "Jm", "consistency", "layer", "features"}."""
    from harness.hooks import layers
    p = lab.policy
    dev = next(p.policy.parameters()).device
    z = torch.zeros(1, 7, device=dev)
    mean = p.post(z).squeeze(0).float().to(dev); std = p.post(z + 1).squeeze(0).float().to(dev) - mean
    for prm in p.policy.parameters():
        prm.requires_grad_(False)
    width = layers(p, "expert")[layer].mlp.down_proj.out_features
    Js = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        bs = [p.batch(o, ins) for o, ins in chunk]
        b = {k: torch.cat([x[k] for x in bs]) for k in bs[0] if k != "task"}; b["task"] = [x["task"][0] for x in bs]
        b = p.policy._prepare_batch(p.pre(b))
        v = torch.zeros(len(chunk), width, device=dev, requires_grad=True)
        h = layers(p, "expert")[layer].mlp.register_forward_hook(lambda m, inp, out: out + v[:, None, :].to(out.dtype))
        try:
            torch.manual_seed(0)
            with torch.enable_grad():
                f = _torch_feats(p.policy._get_action_chunk(b, None) * std + mean, feats)
                rows = [torch.autograd.grad(f[:, k].sum(), v, retain_graph=k < f.shape[1] - 1)[0] for k in range(f.shape[1])]
        finally:
            h.remove()
        Js.append(torch.stack(rows, 1).detach())
    J = torch.cat(Js).float(); Jm = J.mean(0)
    cos = torch.nn.functional.cosine_similarity(J, Jm[None], dim=2).mean(0).cpu().numpy()
    return {"P": torch.linalg.pinv(Jm).cpu(), "Jm": Jm.cpu(), "consistency": cos, "layer": layer,
            "features": EARLY if feats == "early" else E42}

"""Place memories (session 4, skills/place_memory.md): task-free retrieval of where the destination is and which stored
layout adapter applies, from the policy's own activations. Used by tools/retrieval/run_place_bank.py and tools/perception/cf_reach.py.

  F = scene.patch_features(ctx.vla, obs["agentview_image"])        # the policy's SigLIP patch features (32, 32, 768)
  plate_scores(F, keys)      -> {memory: cosine} at each stored plate pixel (E73b: 82/82 frames right)
  plate_search(F, keys)      -> plate pixel anywhere in the frame (E76) ; backproject(px) -> gripper place point (x, y)
  layout_key(ctx, obs)       -> VLM-L2 un-pooled agentview key (E53/E56), one extra forward pass
  best_cosine(k, keys)       -> (name, cosine) of the nearest stored layout key (known layout >= 0.76, E75; scene gate >= 0.66, E83)
Keys: library/adapters/place_keys.npy (plate memories T/A/B: px, key, optional goal), bank_keys*.pt (layouts -> adapters),
scene_keys.pt (all development spatial layouts)."""
from __future__ import annotations

import numpy as np
import torch

ZP = 0.95          # gripper height at placing contact: backprojecting the plate pixel there approximates the eef place point


def _disc(F, px, r=1):
    from tools.perception import scene
    f = F[scene.disc_mask(px, r)].mean(0)
    return f / np.linalg.norm(f)


def plate_scores(F, keys: dict) -> dict:
    """Cosine of the live 3x3-patch disc features at each memory's plate pixel to its stored key."""
    return {k: float(_disc(F, m["px"]) @ m["key"]) for k, m in keys.items()}


def plate_search(F, keys: dict, skip_rows: int = 6):
    """Slide the mean plate key over every 3x3-patch disc; returns (pixel (u, v), score map). Rows above the table skipped."""
    from scipy import ndimage
    K = np.stack([m["key"] for m in keys.values()]).mean(0); K /= np.linalg.norm(K)
    box = ndimage.uniform_filter(F, size=(3, 3, 1), mode="nearest"); box /= np.linalg.norm(box, axis=-1, keepdims=True)
    s = box @ K; s[:skip_rows] = -1
    r, c = np.unravel_index(np.argmax(s), s.shape)
    return np.array([c * 8 + 4, r * 8 + 4]), s


def goal_xy(px, z: float = ZP) -> np.ndarray:
    from tools.perception import scene
    return scene.backproject(px, z)[:2]


def layout_key(ctx, obs) -> torch.Tensor:
    """First-chunk VLM layer-2 MLP output at the 64 agentview tokens, flattened and normalised (one extra forward pass)."""
    from harness.hooks import layers
    from tools.knobs import knobs
    cap = {}
    def grab(m, i, o):
        if "k" not in cap:
            cap["k"] = o.detach()[0, 0:64].float().flatten()
    h = layers(ctx.policy, "vlm")[2].mlp.register_forward_hook(grab)
    try:
        knobs.predict(ctx, obs)
    finally:
        h.remove()
    return cap["k"] / cap["k"].norm()


def best_cosine(k: torch.Tensor, keys: dict):
    """Nearest stored key: keys = {name: tensor} or {name: {"key": tensor, ...}}."""
    sims = {n: float(k @ (v["key"] if isinstance(v, dict) else v).to(k.device) / (v["key"] if isinstance(v, dict) else v).norm())
            for n, v in keys.items()}
    n = max(sims, key=sims.get)
    return n, sims[n]

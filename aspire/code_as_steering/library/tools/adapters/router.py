"""ROUTED ADAPTER (session 7): an adapter is attached for an episode only when the VLA's OWN representation of the current
instruction-in-scene matches the stored task. Key = mean language-token output of VLM layer LAYER (instruction words, which attend
to the images: instruction x scene) and mean agentview-token output (scene), computed on the first observation (one extra forward).
Threshold from hard negatives at compile time (the demo's first frame under the most similar library instructions).
    k = key(policy, obs, instr); match(k, stored) -> (cos_lang, cos_scene)"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from harness.hooks import layers

LAYER = 2


@torch.no_grad()
def key(policy, obs, instr) -> dict:
    """{'lang': (960,), 'scene': (960,)} from VLM layer LAYER's MLP output (padding masked)."""
    p = policy
    batch = p.pre(dict(p.batch(obs, instr)))
    mask = batch["observation.language.attention_mask"][0].bool()
    out = {}
    h = layers(p, "vlm")[LAYER].mlp.register_forward_hook(lambda m, i, o: [out.setdefault("o", o[0].float()), None][1])
    try:
        p.policy.predict_action_chunk(batch)
    finally:
        h.remove()
    o = out["o"]
    lang = o[128:128 + len(mask)][mask]
    return {"lang": lang.mean(0).cpu(), "scene": o[:64].mean(0).cpu()}


def match(k: dict, ref: dict) -> tuple[float, float]:
    return (float(F.cosine_similarity(k["lang"], ref["lang"], dim=0)), float(F.cosine_similarity(k["scene"], ref["scene"], dim=0)))

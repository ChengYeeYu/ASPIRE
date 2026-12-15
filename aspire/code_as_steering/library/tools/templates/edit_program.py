"""Internal-only program: the frozen VLA + PROGRAMMED low-rank weight edits (session 6, weight programming).
EDIT_PATH (.pt) holds {"edits": [{"where": "expert"|"vlm", "layer": L, "param": "self_attn.v_proj.weight", "U": (out, r),
"V": (in, r)}], ...}; each edit adds U @ V^T to that weight for the episode (ctx.edit_weights, undone after). Written by
tools/weight_programs/wprog.py (e.g. instruction -> value associations, E112)."""
import operator
from pathlib import Path

import torch

from harness.hooks import layers

DESCRIPTION = "frozen VLA + programmed low-rank weight edits"
N_ACTION_STEPS = 10
EDIT = Path("EDIT_PATH")


def setup(ctx):
    spec = torch.load(EDIT)
    for e in spec["edits"]:
        W = operator.attrgetter(e["param"])(layers(ctx.policy, e["where"])[e["layer"]])
        U, V = e["U"].to(W.device).float(), e["V"].to(W.device).float()
        ctx.edit_weights(W.data, lambda w, U=U, V=V: (w.float() + U @ V.T).to(w.dtype))

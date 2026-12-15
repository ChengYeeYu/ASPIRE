"""Internal-only program: the frozen VLA + additive vectors on the action expert's residual stream (E116: a one-demo task is
mostly a bias written at the middle of the expert). VEC_PATH (.pt) holds {"v": {L: (720,)}}; each is added after expert layer L
(to its MLP output) at every action token and denoising step."""
from pathlib import Path

import torch

from harness.hooks import layers

DESCRIPTION = "frozen VLA + expert residual vectors (programmed bias)"
N_ACTION_STEPS = 10
VEC = Path("VEC_PATH")


def setup(ctx):
    E = layers(ctx.policy, "expert")
    for L, v in torch.load(VEC)["v"].items():
        v = v.to(E[L].mlp.down_proj.weight.device).float()
        ctx.hook(E[L].mlp, lambda m, i, o, v=v: o + v.to(o.dtype))

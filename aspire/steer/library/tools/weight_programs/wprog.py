"""WEIGHT PROGRAMMING of the frozen SmolVLA (session 6, E112+): write a task into the weights as a few rank-one edits.

The instruction -> value ASSOCIATION (E112): in every cross-attention layer L of the action expert (odd L) v_proj maps the VLM's
cached prefix values x (64 + 64 image tokens, 48 language tokens, 1 state token; 320-d) into what the action tokens read.
    dW_L = u_L k_L^T,   k_L = C_L^-1 kbar_L / (kbar_L^T C_L^-1 kbar_L)
kbar_L = mean language-token value of the task's instruction (computed from the frozen model, closed form), C_L = second moment of
the tokens the edit must NOT fire on (prefix tokens of many tasks, or other instructions' words). The edit writes u_L on this
instruction's words and ~nothing elsewhere. u_L (320 numbers per layer) comes from one demo (fit_values: flow loss, gradient on
u only, ~30 s) or from a predictor (meta-learning, E113).

  keys = build_keys(policy, lab, tasks)                    # {'C', 'kbar', 'ltok'} over LIBERO-90 demos, once (~2 min)
  a = Assoc(policy, key_for(keys, kbar_of(policy, lab, obs, instr), mode='lang'))
  a.fit(policy, episodes)                                  # u from demos
  save_edit(a, path)                                       # -> programs/templates/edit_program.py (internal-only program)
"""
from __future__ import annotations

import torch

from steer import lora
from steer.hooks import layers

ODD = list(range(1, 16, 2))
LANG = slice(128, 176)


def _dev(policy):
    return next(policy.policy.parameters()).device


def lang_mask(policy, obs, instr) -> torch.Tensor:
    b = policy.pre(dict(policy.batch(obs, instr)))
    return b["observation.language.attention_mask"][0].bool().cpu()


@torch.no_grad()
def capture_values(policy, lab, obs, instr, Ls=ODD) -> dict:
    """Input of the expert's v_proj (the VLM's prefix values) at layers Ls: {L: (177, 320)}."""
    E, got, hs = layers(policy, "expert"), {}, []
    for L in Ls:
        hs.append(E[L].self_attn.v_proj.register_forward_pre_hook(
            lambda m, i, L=L: got.__setitem__(L, i[0][0].float().cpu())))
    try:
        lab.chunk(obs, instr)
    finally:
        for h in hs:
            h.remove()
    return got


def kbar_of(policy, lab, obs, instr, Ls=ODD) -> dict:
    """Mean language-token value of an instruction (one observation is enough: E112 keys vary little with the image)."""
    g, m = capture_values(policy, lab, obs, instr, Ls), lang_mask(policy, obs, instr)
    return {L: g[L][LANG][m].mean(0) for L in Ls}


def key_for(keys: dict, kbar: dict, mode: str = "lang", exclude=None, ridge: float = 0.05) -> dict:
    """Whitened key per layer. mode 'all': C over all prefix tokens; 'lang': C over other instructions' word tokens (separates
    minimal pairs: bottom/top drawer, red/white mug); 'mix': lang + 0.1 all."""
    out = {}
    for L, kb in kbar.items():
        if mode == "all":
            C = keys["C"][L]
        else:
            T = torch.cat([v[L] for b, v in keys["ltok"].items() if b != exclude])
            C = T.T @ T / len(T) + (0.1 * keys["C"][L] if mode == "mix" else 0)
        C = C + ridge * C.diag().mean() * torch.eye(C.shape[0])
        ks = torch.linalg.solve(C, kb)
        out[L] = ks / (ks @ kb)
    return out


class Assoc:
    """dW_L = u_L k_L^T on expert v_proj at the layers of `k`, applied as forward hooks while fitting/scoring (exactly linear)
    and as real weight edits in programs (edit_program.py)."""

    def __init__(self, policy, k: dict, u: dict | None = None):
        dev = _dev(policy)
        self.policy, self.E, self.hs = policy, layers(policy, "expert"), []
        self.k = {L: v.to(dev).float() for L, v in k.items()}
        self.u = {L: (u[L].to(dev).float().clone() if u else torch.zeros(len(v), device=dev)).requires_grad_(True)
                  for L, v in self.k.items()}

    def on(self, scale: float = 1.0):
        for L in self.k:
            def h(m, i, o, L=L):
                return o + (scale * (i[0].float() @ self.k[L]).unsqueeze(-1) * self.u[L]).to(o.dtype)
            self.hs.append(self.E[L].self_attn.v_proj.register_forward_hook(h))
        return self

    def off(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def __enter__(self):
        return self.on()

    def __exit__(self, *a):
        self.off()

    def fit(self, episodes, steps: int = 200, lr: float = 1e-2, accum: int = 4, seed: int = 0):
        data = list(lora.examples(self.policy, episodes))
        vla = self.policy.policy
        for p in vla.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam(list(self.u.values()), lr=lr)
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        vla.train()
        self.on()
        try:
            for _ in range(steps):
                for i in torch.randint(len(data), (accum,), generator=g).tolist():
                    loss, _ = vla.forward(self.policy.pre(dict(data[i])))
                    (loss / accum).backward()
                opt.step()
                opt.zero_grad()
        finally:
            vla.eval()
            self.off()
        return self

    def state(self) -> dict:
        return {"k": {L: v.cpu() for L, v in self.k.items()}, "u": {L: v.detach().cpu() for L, v in self.u.items()}}


def save_edit(a: Assoc | dict, path, **meta) -> None:
    """Write the association as an edit spec for programs/templates/edit_program.py."""
    st = a.state() if isinstance(a, Assoc) else a
    edits = [{"where": "expert", "layer": int(L), "param": "self_attn.v_proj.weight", "U": st["u"][L].float()[:, None],
              "V": st["k"][L].float()[:, None]} for L in st["u"]]
    torch.save({"edits": edits, "kind": "instruction->value association (E112)", **meta}, path)


class Vec:
    """Additive vectors on the residual after expert layer L (added to its MLP output) (every action token, every denoising step): {L: (720,)}.
    The keyless baseline of Assoc (E116): if a task were a constant bias of the action expert, one vector would carry it."""

    def __init__(self, policy, Ls, v: dict | None = None, where: str = "expert"):
        dev = _dev(policy)
        self.policy, self.E, self.hs = policy, layers(policy, where), []
        w = self.E[0].mlp.down_proj.out_features
        self.v = {L: (v[L].to(dev).float().clone() if v else torch.zeros(w, device=dev)).requires_grad_(True) for L in Ls}

    def on(self, scale: float = 1.0):
        for L in self.v:
            def h(m, i, o, L=L):
                if isinstance(o, tuple):
                    return (o[0] + (scale * self.v[L]).to(o[0].dtype),) + tuple(o[1:])
                return o + (scale * self.v[L]).to(o.dtype)
            self.hs.append(self.E[L].mlp.register_forward_hook(h))   # SmolVLA calls layer submodules, not the layer
        return self

    off, __enter__, __exit__ = Assoc.off, Assoc.__enter__, Assoc.__exit__

    def fit(self, episodes, steps: int = 200, lr: float = 1e-2, accum: int = 4, seed: int = 0):
        self.u = self.v                                   # Assoc.fit optimises self.u
        return Assoc.fit(self, episodes, steps, lr, accum, seed)

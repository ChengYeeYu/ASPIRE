"""Weight circuits: APPENDED units in a SwiGLU MLP (session 7). An appended unit n computes
    out += silu(g_n . x) * (u_n . x) * w_n          (x = the MLP input, i.e. the post-attention RMS-normed residual)
so a pair of units with the same gate row and opposite up rows, offset by T in the gate, gives a CLIPPED RAMP
    [silu(a) - silu(a - T)] * w  ~  clip(a, 0, T) * w
that switches a fixed write w on in one situation (a = alpha * probe logit) and is exactly 0 elsewhere up to silu's tail.
The original 2048 units are untouched: old behaviour changes only where the new units fire (a dedicated path).

    C = Circuit(layer=4, where='expert')
    C.ramp(gate=g_row, const=c_row, T=4.0, write=w_col, name='descend')   # gate row already includes the bias via c_row
    with C.attached(policy): ...                                          # lab use; programs: C.install(ctx)
    C.save(path); Circuit.load(path)

Bias: Llama-style MLPs have no bias; `const` is a row whose dot product with x is ~1 on every token (from const_row()).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def const_row(X: torch.Tensor) -> tuple[torch.Tensor, float]:
    """A row r with r . x ~ 1 for the MLP inputs X (n, d): the normalised mean direction scaled by 1/E[m.x].
    Returns (r, coefficient of variation of m.x) - the CV says how constant the 'bias' really is."""
    m = X.mean(0); m = m / m.norm()
    p = X @ m
    return m / p.mean(), float(p.std() / p.mean())


class Circuit:
    def __init__(self, layer: int, where: str = 'expert'):
        self.layer, self.where = layer, where
        self.G, self.U, self.W, self.names = [], [], [], []

    def unit(self, gate: torch.Tensor, up: torch.Tensor, write: torch.Tensor, name: str = ''):
        self.G.append(gate.float().cpu()); self.U.append(up.float().cpu()); self.W.append(write.float().cpu()); self.names.append(name)

    def ramp(self, gate: torch.Tensor, const: torch.Tensor, T: float, write: torch.Tensor, name: str = ''):
        """Two units: silu(gate.x) * (const.x) * write/T... - silu(gate.x - T) * (const.x) * write/T => clip(gate.x, 0, T) * write / T
        (write = the full vector added when fully on)."""
        self.unit(gate, const, write / T, name + '+')
        self.unit(gate - T * const, -const, write / T, name + '-')

    @property
    def n(self) -> int:
        return len(self.G)

    def tensors(self):
        return torch.stack(self.G), torch.stack(self.U), torch.stack(self.W, 1)

    def n_params(self) -> int:
        return sum(g.numel() + u.numel() + w.numel() for g, u, w in zip(self.G, self.U, self.W))

    def _grown(self, mlp):
        G, U, W = self.tensors()
        dev, dt = mlp.gate_proj.weight.device, mlp.gate_proj.weight.dtype
        d_in, d_hid = mlp.gate_proj.in_features, mlp.gate_proj.out_features
        g = torch.nn.Linear(d_in, d_hid + self.n, bias=False).to(dev, dt)
        u = torch.nn.Linear(d_in, d_hid + self.n, bias=False).to(dev, dt)
        dn = torch.nn.Linear(d_hid + self.n, mlp.down_proj.out_features, bias=False).to(dev, dt)
        with torch.no_grad():
            g.weight[:d_hid] = mlp.gate_proj.weight; g.weight[d_hid:] = G.to(dev, dt)
            u.weight[:d_hid] = mlp.up_proj.weight; u.weight[d_hid:] = U.to(dev, dt)
            dn.weight[:, :d_hid] = mlp.down_proj.weight; dn.weight[:, d_hid:] = W.to(dev, dt)
        for m in (g, u, dn):
            m.weight.requires_grad_(False)
        return g, u, dn

    def _mlp(self, policy_or_layers):
        from harness.hooks import layers
        L = layers(policy_or_layers, self.where) if not isinstance(policy_or_layers, torch.nn.ModuleList) else policy_or_layers
        return L[self.layer].mlp

    @contextmanager
    def attached(self, policy):
        mlp = self._mlp(policy)
        old = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        mlp.gate_proj, mlp.up_proj, mlp.down_proj = self._grown(mlp)
        try:
            yield self
        finally:
            mlp.gate_proj, mlp.up_proj, mlp.down_proj = old

    def install(self, ctx):
        """In a program's setup(ctx): swap the layer's MLP projections for grown copies (restored after the episode)."""
        layers_ = ctx.expert_layers if self.where == 'expert' else ctx.vlm_layers
        mlp = layers_[self.layer].mlp
        g, u, dn = self._grown(mlp)
        # ctx.patch restores with delattr when the attribute is not in obj.__dict__ (submodules live in _modules), which would
        # delete the original projections: patch the whole _modules dict instead (it is in __dict__, restored by setattr).
        mods = dict(mlp._modules)
        mods.update(gate_proj=g, up_proj=u, down_proj=dn)
        ctx.patch(mlp, '_modules', mods)

    def save(self, path, **meta):
        G, U, W = self.tensors()
        torch.save({'layer': self.layer, 'where': self.where, 'G': G, 'U': U, 'W': W, 'names': self.names, **meta}, path)

    @classmethod
    def load(cls, path) -> 'Circuit':
        d = torch.load(path)
        c = cls(d['layer'], d['where'])
        for i in range(len(d['names'])):
            c.unit(d['G'][i], d['U'][i], d['W'][:, i], d['names'][i])
        c.meta = {k: v for k, v in d.items() if k not in ('G', 'U', 'W')}
        return c


@contextmanager
def attached_all(policy, circuits):
    """Attach several circuits (different layers) at once."""
    from contextlib import ExitStack
    with ExitStack() as st:
        for c in circuits:
            st.enter_context(c.attached(policy))
        yield

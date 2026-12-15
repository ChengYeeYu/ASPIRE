"""DEDICATED TASK PATH (session 7, target 3; the Kinetix analogue): a few APPENDED units per expert layer that switch on only for
one task, so old tasks are untouched by design.

At each layer L in Ls, 2k appended SwiGLU units (tools/weight_programs/wcircuit.py) compute
    out_L += s_L(x) * sum_j (u_j . x) w_j,      s_L(x) = [silu(a) - silu(a - T)] / T in [0, 1],  a = alpha (g_L . x + b_L - margin)
- the GATE row g_L is written in closed form: a logistic detector of 'this instruction in this scene' on the MLP input x, trained
  against the demo's own frames under OTHER instructions (minimal pairs: same image, other words) and other tasks' frames (bank);
- the k (up row u_j, write w_j) pairs are fitted to the demonstration (flow loss) THROUGH the fixed gate: the programmer fixes WHEN,
  the demo fixes WHAT. Where the gate is off, s = 0 and the VLA is exactly the frozen one (up to silu's tail, < 1e-3 at a < -8).

    bank = build_bank(policy, lab, tasks)                       # negatives from library tasks, once
    tp = TaskPath(policy, Ls=(3, 7, 11), k=4)
    tp.detect(lab, demo_eps, instr, bank)                       # closed-form gates
    tp.fit(demo_eps)                                            # u, w from the demo
    tp.save(path)  -> circuits for with_circuit.py (no runtime code)
"""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F

from harness import lora
from harness.hooks import layers

STEPS = (5, 6, 7, 8, 9)                     # flow steps whose token-mean MLP input feeds the detector (the late steps act, E63)


def _dev(policy):
    return next(policy.policy.parameters()).device


@torch.no_grad()
def capture_x(policy, lab, obs, instr, Ls) -> dict:
    """{L: (len(STEPS), 720)} token-mean MLP inputs at the chosen flow steps (one forward pass)."""
    E = layers(policy, 'expert'); buf = {L: [] for L in Ls}; hs = []
    for L in Ls:
        hs.append(E[L].mlp.register_forward_pre_hook(lambda m, i, L=L: [buf[L].append(i[0][0].float().mean(0).cpu()), None][1]))
    try:
        lab.chunk(obs, instr)
    finally:
        for h in hs:
            h.remove()
    return {L: torch.stack([buf[L][s] for s in STEPS]) for L in Ls}


def words(s: str) -> set:
    return set(re.findall(r"[a-z]+", s.lower()))


def build_bank(policy, lab, items, Ls, frames=(0, 0.5, 0.85)) -> dict:
    """items = [(episode, instruction)]: x at a few frames of each -> {'X': {L: (n, 720)}, 'instr': [...]} (negatives)."""
    X = {L: [] for L in Ls}; ins = []
    for ep, instr in items:
        for fr in frames:
            i = min(int(fr * len(ep)), len(ep) - 1)
            c = capture_x(policy, lab, ep.obs(i), instr, Ls)
            for L in Ls:
                X[L].append(c[L])
            ins += [instr] * len(STEPS)
    return {'X': {L: torch.cat(v) for L, v in X.items()}, 'instr': ins}


def crow_of(X: torch.Tensor):
    m = X.mean(0); m = m / m.norm(); p = X @ m
    return m / p.mean(), float(p.std() / p.mean())


class TaskPath:
    def __init__(self, policy, Ls=(3, 7, 11), k: int = 4, T: float = 2.0, seed: int = 0):
        self.policy, self.Ls, self.k, self.T = policy, list(Ls), k, T
        self.E = layers(policy, 'expert'); dev = _dev(policy)
        g = torch.Generator().manual_seed(seed)
        self.U = {L: (torch.randn(k, 720, generator=g) / 720 ** 0.5).to(dev).requires_grad_(True) for L in self.Ls}
        self.W = {L: torch.zeros(720, k, device=dev).requires_grad_(True) for L in self.Ls}
        self.gate, self.hs, self.info = {}, [], {}

    # ---- WHEN: closed-form detectors -------------------------------------------------------------------------------------
    def detect(self, lab, eps, instr, bank, n_hard: int = 12, alpha_target: float = 6.0, margin_q: float = 0.0,
               log=print):
        """Gate rows from positives (demo frames x instr) vs hard negatives (the same frames x the n_hard bank instructions
        sharing most words) and the bank (other tasks' frames). alpha scales the median positive logit to alpha_target."""
        from sklearn.linear_model import LogisticRegression
        others = sorted({s for s in bank['instr'] if s != instr}, key=lambda s: -len(words(s) & words(instr)) / len(words(s) | words(instr)))
        hard = others[:n_hard]
        P = {L: [] for L in self.Ls}; N = {L: [] for L in self.Ls}
        for ep in eps:
            for i in range(0, len(ep), max(1, len(ep) // 12)):
                o = ep.obs(i)
                c = capture_x(self.policy, lab, o, instr, self.Ls)
                for L in self.Ls:
                    P[L].append(c[L])
                for h in hard[: max(3, n_hard // 2)] if i % 2 else hard:
                    c = capture_x(self.policy, lab, o, h, self.Ls)
                    for L in self.Ls:
                        N[L].append(c[L])
        keep = torch.tensor([s != instr for s in bank['instr']])
        for L in self.Ls:
            Xp = torch.cat(P[L]); Xn = torch.cat(N[L] + [bank['X'][L][keep]])
            X = torch.cat([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
            mu, sd = X.mean(0), X.std(0) + 1e-6
            clf = LogisticRegression(C=0.05, max_iter=5000, class_weight='balanced').fit(((X - mu) / sd).numpy(), y)
            w = torch.tensor(clf.coef_[0], dtype=torch.float32) / sd
            b = float(clf.intercept_[0]) - float(w @ mu)
            crow, cv = crow_of(X)
            lg = X @ w + b * (X @ crow)
            lp, ln = lg[: len(Xp)], lg[len(Xp):]
            nh = sum(len(t) for t in N[L])
            margin = float(ln[:nh].max()) * margin_q if margin_q else 0.0
            alpha = alpha_target / max(float(lp.median()) - margin, 1e-3)
            self.gate[L] = dict(g=alpha * (w + (b - margin) * crow), crow=crow)
            a = alpha * (lg - margin)
            self.info[L] = dict(alpha=alpha, cv=cv, pos_med=float(a[: len(Xp)].median()), pos_min=float(a[: len(Xp)].min()),
                                hard_max=float(a[len(Xp):len(Xp) + nh].max()), hard_med=float(a[len(Xp):len(Xp) + nh].median()),
                                bank_max=float(a[len(Xp) + nh:].max()), n_pos=len(Xp), n_hard=nh)
            log(f'gate L{L}: {self.info[L]}')
        self.hard = hard
        return self

    # ---- WHAT: fitted writes through the gate -----------------------------------------------------------------------------
    def _s(self, L, x):
        a = x @ self.gate[L]['g'].to(x.device, x.dtype)
        return (F.silu(a) - F.silu(a - self.T * (x @ self.gate[L]['crow'].to(x.device, x.dtype)))) / self.T

    def on(self, scale: float = 1.0):
        for L in self.Ls:
            def h(m, i, o, L=L):
                x = i[0].float()
                add = self._s(L, x).unsqueeze(-1) * ((x @ self.U[L].T) @ self.W[L].T)
                return o + (scale * add).to(o.dtype)
            self.hs.append(self.E[L].mlp.register_forward_hook(h))
        return self

    def off(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def __enter__(self):
        return self.on()

    def __exit__(self, *a):
        self.off()

    def gate_values(self, lab, obs, instr) -> dict:
        """Mean gate s_L over tokens and late steps for one observation (diagnostics)."""
        out = {L: [] for L in self.Ls}; hs = []
        for L in self.Ls:
            hs.append(self.E[L].mlp.register_forward_pre_hook(
                lambda m, i, L=L: [out[L].append(float(self._s(L, i[0].float()).mean())), None][1]))
        try:
            with torch.no_grad():
                lab.chunk(obs, instr)
        finally:
            for h in hs:
                h.remove()
        return {L: float(np.mean(v[-5:])) for L, v in out.items()}

    def fit(self, episodes, steps: int = 200, lr: float = 1e-3, accum: int = 4, seed: int = 0, protect=None, lam: float = 1.0,
            wd: float = 0.0):
        """Flow loss on the demo through the gates; protect = batches (protect_examples) whose label is the FROZEN chunk: the
        writes are also trained to leave those (hard negatives: same frames under other instructions, old tasks) unchanged."""
        data = list(lora.examples(self.policy, episodes))
        prot = list(protect or [])
        vla = self.policy.policy
        for p in vla.parameters():
            p.requires_grad_(False)
        params = list(self.U.values()) + list(self.W.values())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
        vla.train(); self.on()
        try:
            for _ in range(steps):
                for i in torch.randint(len(data), (accum,), generator=g).tolist():
                    loss, _ = vla.forward(self.policy.pre(dict(data[i])))
                    (loss / accum).backward()
                if prot:
                    for i in torch.randint(len(prot), (accum,), generator=g).tolist():
                        loss, _ = vla.forward(self.policy.pre(dict(prot[i])))
                        (lam * loss / accum).backward()
                opt.step(); opt.zero_grad()
        finally:
            vla.eval(); self.off()
        return self

    # ---- old behaviour to protect -------------------------------------------------------------------------------------------
    def protect_examples(self, lab, pairs):
        """pairs = [(obs, instruction)] -> training batches labelled with the FROZEN VLA's own chunk (path off)."""
        out = []
        for obs, ins in pairs:
            a = torch.from_numpy(lab.chunk(obs, ins)).float()
            b = self.policy.batch(obs, ins)
            b["action"] = a.unsqueeze(0); b["action_is_pad"] = torch.zeros(1, len(a), dtype=torch.bool)
            out.append(b)
        return out

    # ---- export: appended units, no runtime code ---------------------------------------------------------------------------
    def circuits(self):
        from tools.weight_programs.wcircuit import Circuit
        out = []
        for L in self.Ls:
            C = Circuit(L)
            g, crow = self.gate[L]['g'].cpu(), self.gate[L]['crow'].cpu()
            for j in range(self.k):
                u, w = self.U[L][j].detach().cpu(), self.W[L][:, j].detach().cpu()
                C.unit(g, u, w / self.T, f'task{j}+')
                C.unit(g - self.T * crow, -u, w / self.T, f'task{j}-')
            out.append(C)
        return out

    def n_params(self) -> dict:
        n_units = 2 * self.k * len(self.Ls)
        return dict(units=n_units, numbers=n_units * 3 * 720, fitted=self.k * len(self.Ls) * 1440, closed_form=len(self.Ls) * 720 * 2)

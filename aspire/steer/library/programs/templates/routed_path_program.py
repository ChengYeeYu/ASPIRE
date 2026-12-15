"""Generated ROUTED TASK PATH program (session 7; test design from GPT-6.2 Astra): the fitted task-path units (up/write pairs of
E125b) are installed for the episode with their gate forced fully ON, only if the VLA's own instruction x scene key matches the
stored key (tools/adapters/router.py); otherwise the frozen VLA. Isolates routing (hard, per episode) from what the path learned."""
import torch

from tools.adapters import router
from tools.weight_programs.wcircuit import Circuit

PATHS = CIRCUIT_LIST
KEY = torch.load("KEY_PATH")
N_ACTION_STEPS = 10
DESCRIPTION = "routed task path (hard episode gate)"
A_ON = 20.0


def setup(ctx):
    ctx.memory["decided"] = False


def program(t, obs, internals, ctx):
    st = ctx.memory
    if not st["decided"]:
        st["decided"] = True
        cl, cs = router.match(router.key(ctx.policy, obs, ctx.instruction), KEY)
        on = cl >= KEY["TL"] and cs >= KEY["TS"]
        ctx.log("route", {"cos_lang": round(cl, 4), "cos_scene": round(cs, 4), "on": on})
        if on:
            for p in PATHS:
                C = Circuit.load(p)
                for i in range(0, C.n, 2):            # unit pairs (g, u, w/T), (g - T crow, -u, w/T): T crow = g_plus - g_minus
                    Tc = C.G[i] - C.G[i + 1]
                    C.G[i] = A_ON * Tc / 2.0          # a = A_ON (T crow . x ~ T = 2)
                    C.G[i + 1] = C.G[i] - Tc
                C.install(ctx)
    return []

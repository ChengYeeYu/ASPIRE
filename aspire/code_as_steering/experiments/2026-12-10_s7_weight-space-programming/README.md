# 2026-12-10_s7_weight-space-programming

Focus: compiled circuits, proprio anchor, dedicated task path, routed LoRA. Experiments E118-E126. Reconstructed on 2026-12-15 from the agent's `notes/SUMMARY.md` and
`notes/JOURNAL.md` (the full journal of this session is [JOURNAL.md](JOURNAL.md)). Code of this session (program versions in
`programs/candidates/`, lab scripts in `notes/lab/`) is archived: [GitHub at 64f8ff6](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/steer/library) and
`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`. Held-out rows: `library/INDEX.md`.

## Results (from the journal; the agent did not write a summary block)

| entry | new tasks (6 libero_90, held-out 20-29) | trained-task damage (/20, frozen 19) |
|---|---|---|
| frozen | 1/60 | 19 |
| one-demo LoRA, better recipe (`demolora_b`) | 35/60 | 0, 16, 0, 0, 1, 16 |
| **routed LoRA** (`programs/adapt/adapt_routed.py`) | **33/60** | 18.7 mean |
| dedicated task path, 24 appended units (`programs/adapt/adapt_taskpath.py`) | 15/60 | 17.7 mean |
| task path with the routed hard gate (4 tasks) | 15/40 (routed LoRA 24/40) | |
| no-demo procedure (adapt.py v9) | stopped after 2 tasks: 0/10, 0/10 | |

## Findings
- E118-E120: the expert does not carry where the plate is; one programmed head reads it to ~11 cm at best (E126, Astra-assisted
  differential readout: ~8 cm). Placing needs ~3 cm, so perception stays in program code.
- E121-E122: a 3-KV-head proprio circuit (expert L1 group 3, L3 groups 1 and 3) carries the pull and the descent decision.
  Subtracting its direction makes hovering worse: the descent needs a positive match with the memorised point (an anchor).
- Re-anchor test: the anchor bends ~10 cm, not 15-20 cm.
- E124: two appended units ("holding over the plate" → z knob) raise P(descend) offline (0.24 → 0.55) but not success in sim.
- E125/E125b: a dedicated task path fixes WHERE a change may act (gate + protect set); the demo fixes WHAT. Protects old tasks by
  construction, but compiles less of the task than a LoRA in closed loop (capacity).
- Routing by the VLA's own instruction key keeps the one-demo LoRA's gain and removes its damage.

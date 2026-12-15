# tools/weight_programs: write a task into the weights directly

**Problem it solves.** Replace a trained adapter by a minimal, explained weight change: a few rank-one edits, or a few new units
that switch on only for one task, so old tasks are untouched by design.

## Files

| file | API / CLI | what |
|---|---|---|
| `wprog.py` | `Assoc`, `Vec`, `key_for`, `kbar_of`, `save_edit`, `ODD` | instruction-keyed rank-one value edits on the odd (cross-attention) expert layers (E112); one bias vector (E116) |
| `compile_assoc.py` | CLI `--out --instr --mode demos...` | demos → association or vector edit + a program (`tools/templates/edit_program.py`, `vec_program.py`) |
| `wcircuit.py` | `Circuit` (`unit`, `ramp`, `attached`, `install`, `save/load`), `const_row` | APPENDED SwiGLU units in any MLP (original units untouched); unit pairs = clipped ramp switch |
| `taskpath.py` | `TaskPath` (`detect`, `fit(protect=...)`, `protect_examples`, `circuits`, `gate_values`), `build_bank`, `capture_x` | DEDICATED TASK PATH: closed-form gates detect "this instruction in its scene" vs minimal pairs; writes fitted on one demo; protect loss keeps old tasks |
| `compile_taskpath.py` | CLI | one demo → task-path circuits → program (`tools/templates/circuit_program.py`) |

Assets (`assets/`): `keys_l90.pt` (instruction keys of the 63 meta-train tasks, for associations), `taskpath_bank_L3_7_11.pt`,
`taskpath_oldbank_L3_7_11.pt` (negative banks for the task-path gates).

## Evidence (12 or 6 new libero_90 tasks, held-out 20-29, one demo)

| change | size | result | one-demo LoRA |
|---|---|---|---|
| instruction-keyed associations (`wprog.Assoc`) | 2,560 numbers | 27/120 | 33/120 |
| one bias vector after expert L7 (`wprog.Vec`) | 720 numbers | 11/120 | |
| dedicated task path (`taskpath`) | 0.012% of weights | 15/60, old tasks protected (17.7/20 vs frozen 19) | 35/60, damage 0-16/20 |
| task path with a hard routed gate | same | 15/40 vs routed LoRA 24/40 | capacity is the limit |

**Negative.** Zero-shot prediction of edit values from the instruction key (mean, ridge, kNN) hurts; task arithmetic over scene ×
goal does not beat frozen. Subtracting the proprio direction makes hovering worse (E122); a linear re-anchor bends the descent
anchor ~10 cm, not 20 (E121). Associations leak to minimal-pair instructions (top/bottom drawer) unless protected (E125b).

Write-up: [`skills/weight_programs.md`](../../skills/weight_programs.md).

## Run programs

| program | what |
|---|---|
| `adapt_taskpath.py` | adaptation entry: one demo → dedicated task path (`scripts/pipeline/adapt.py --entry library/tools/weight_programs/adapt_taskpath.py`) |
| `adapt_assoc.py` | adaptation entry: demos → instruction → value association |

## Sources

- "Sparks of Weight-Space Programming" (Takehi et al., MIT, 2026), the operator's reference for session 7:
  https://rikiyat.github.io/blog/weight-space-programming/.
- ROME (Meng et al., 2022): https://arxiv.org/abs/2202.05262. The rank-one key → value form of the associations.
- Task arithmetic (Ilharco et al., 2022): https://arxiv.org/abs/2212.04089 (negative here).
- Own findings: E102-E117 (session 6), E118-E126 (session 7):
  [`experiments/2026-12-07_s6_weight-programming`](../../../experiments/2026-12-07_s6_weight-programming/README.md),
  [`experiments/2026-12-10_s7_weight-space-programming`](../../../experiments/2026-12-10_s7_weight-space-programming/README.md).

The ROME and task-arithmetic links were added during the 2026-12-15 restructure.

# Weight programs in SmolVLA (session 7, E118-E125)

Evidence numbers refer to `notes/JOURNAL.md` (session 7) and `notes/lab/e118*.py` ... `e125*.py`.

## 1. A tool: appended units (tools/weight_programs/wcircuit.py)
- The expert MLPs are SwiGLU (`down(silu(gate x) * up x)`, no biases). Extra units can be APPENDED (2048 -> 2048 + n) by growing
  gate/up/down; the original units are untouched, so the old function changes only where the new units fire.
- A unit pair with the same gate row, opposite up rows and gates offset by T is a CLIPPED RAMP: `[silu(a) - silu(a - T)]/T` in
  [0, 1], ~0 for a < -4. A near-constant row of the RMS-normed MLP input (normalised mean direction, CV 3-7%) gives the bias.
- So a weight program = (WHEN: a gate row written in closed form, e.g. a logistic probe) x (WHAT: a write vector, closed form such
  as a knob column, or fitted). Loading the units is the whole program (programs/templates/circuit_program.py).
- Harness note: `ctx.patch(module, 'child', new)` deletes the child on restore (submodules are not in `__dict__`); patch
  `module._modules` instead (`Circuit.install`).

## 2. What the expert can and cannot read (for compiling the session-4 controller)
| signal | linearly readable in the expert MLP input? | evidence |
|---|---|---|
| holding | yes, AUC 0.97 (L0), 0.99 (L1+) | E118 |
| eef x, y | yes, R2 0.95 (L0), 0.99 (L1+) | E118 |
| plate displacement (where the plate is) | NO (leave-layout-out R2 < 0 at L0-L8) | E118 |
| 'holding the object over the plate' (image-based) | yes, AUC 0.92-0.94 leave-layout-out at L1-L8 (proprio alone 0.62) | E123 |
| hand-to-plate error vector | no (R2 0.35/0.55, proprio alone 0.27/0.45) | E123b |
| plate tokens in the VLM's post-RoPE keys read by odd expert layers | yes, AUC 0.98, argmax on the plate 79% | E119 |
| token grid position | keys (RoPE) R2 0.99/0.86; values (content) only 0.8 | E119 |
| plate POSITION through one programmed head (or 3-6 heads + sink) | ~11 cm median error at best; 6 cm even with perfect token positions | E119, E120 |
=> the image tracker of dest_swap_kb (feature template vs a stored reference frame, ~1 patch precision) has no counterpart inside
the network at the precision placing needs; 'holding', 'where the hand is' and 'over the plate' do.

## 3. The proprio anchor (the 'hover' / capture radius, target 2)
- The proprio state's control of both the near-term pull toward the memorised place point and the descent decision is read
  through the STATE token by three KV heads: expert L1 group 3 (q heads 10, 11), L3 groups 1 (q 3-5) and 3 (q 10, 11); patching
  the state K/V at all odd layers gives 85-94% of the virtual-frame effect, these heads ~all of it (E121, E121b). Pull and
  descent co-vary in every head: no head separates them.
- It is an ANCHOR, not a failure feature: projecting the eef-xy directions out of these heads' k/v (or shrinking them) makes the
  hover WORSE (descent 24% -> 10%, E122). Re-anchoring them by -J.delta while holding bends the carry ~6-10 cm then saturates
  (0/10 swap 2, reanchor.py). Damage of the projection on trained chunks 0.6-2.5 cm.
- The expert still knows from the images that it is over the plate (E123): a 2-unit appended circuit at L4 (gate = that probe,
  write = closed-form z knob) doubles the planned descent on hover frames offline (E124), but in closed loop the remaining swap
  failures are xy misalignments (5-9 cm), so it adds nothing to dest_swap_kb (4/10 vs ~4/10).

## 4. Dedicated task paths (target 3)
- 24 appended units at expert L3/L7/L11 (51,840 numbers, 0.012% of the weights; 17,280 fitted to one demo): closed-form gates
  (instruction-in-scene detector; negatives = the same demo frames under the most similar instructions + other tasks' frames +
  old-task frames) and up/write pairs fitted through the gates with a PROTECT loss (frozen chunks on the hard negatives and old
  tasks). Offline: 72% of the one-demo LoRA gain (error .490 vs .455, frozen .578) with minimal-pair leaks <= +0.03
  (unprotected path +0.14; E112 association +0.19).
- Without the protect loss the same path has the same mean gain but leaks on minimal pairs: gates generalise to 0.10-0.16 on
  'top' vs 'bottom drawer' and large writes amplify that. Specificity has to be written into the fit, not only into the gate.
- Baseline contrast: the fair one-demo LoRA (demolora_b) breaks old tasks: libero_90 0 10/10 but damage check 19/20 -> 0/20.

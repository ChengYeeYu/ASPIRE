# Skills: what works, when to use it, and the evidence

Read this first on a new task. Each file is a write-up of one area; code lives in `../tools/<method>/`, the history of each run in
`../../experiments/`.

## What works (held-out, frozen VLA → program)

| situation | do this first | tool | evidence |
|---|---|---|---|
| paraphrased instruction, unknown verb | rewrite into the training dialect, or edit the word inside the network (text unchanged) | `tools/language` | goal_lan 7: 1 → 29/30 both ways; 10/10 spatial_lan promoted |
| object or plate moved (`*_swap`) | internal knob controller as a teacher → self-distil its successes into an adapter | `tools/knobs`, `tools/adapters` | spatial_swap 2: 0 → 18/30 (controller), 28/30 (adapter) |
| several swapped layouts, no task id | retrieve the place memory from the policy's own features, switch it on after the lift | `tools/place_memory/run_place_bank.py` | 129/240 over 8 layouts |
| new task, a trained skill of the scene contains it | retrieve the skill, then distil relabelled with the new wording | `tools/retrieval`, `tools/adapters` | 17/130 → 82/130 |
| new task with one demo, old tasks must not break | LoRA with the better recipe, **routed** by the VLA's own instruction × scene key | `tools/adapters/router.py` | 33/60, damage 18.7/20 (frozen 19/20) |
| smallest explained change | instruction-keyed associations or a dedicated task path | `tools/weight_programs` | 27/120 (2,560 numbers); 15/60 (0.012%) |

General rules learned the hard way: the VLA's own actions distil, program-written ones do not; **when** an intervention acts
matters as much as what it does; confirm every offline result in the simulator.

## Files

| file | content |
|---|---|
| [`recipes.md`](recipes.md) | what to try first on a new target, in order, with evidence |
| [`network_map.md`](network_map.md) | what lives where in smolvla_libero (layers, tokens, heads) |
| [`language.md`](language.md) | how the instruction is read; why paraphrases fail |
| [`action_expert.md`](action_expert.md) | how the action expert plans; knobs; descent and release; flow steps |
| [`swap.md`](swap.md) | swapped layouts: what the frozen policy does, what moves it |
| [`place_memory.md`](place_memory.md) | reusing layout adapters across layouts (phase gating, retrieval) |
| [`meta_learning.md`](meta_learning.md) | new tasks: goal containment, scene habit, relabelled distillation |
| [`weight_programs.md`](weight_programs.md) | weight-space programming: circuits, task paths, the proprio anchor |
| [`discoveries.md`](discoveries.md) | ledger: every intervention, how it was found, data and cost |
| [`literature.md`](literature.md), [`literature_review.md`](literature_review.md) | papers on inference-time steering, with links and recipes for SmolVLA |

## How to update (agent)

After a run, add what worked (or a negative result that saves time) to the matching file: one short entry with the evidence and
a link to `experiments/<date>_<topic>/<suite>__<task>/`. Update the table above when a new best result is verified.

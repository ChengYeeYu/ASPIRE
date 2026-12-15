# tools/retrieval: reuse trained skills for a new task

**Problem it solves.** Many new tasks are a sub-goal of a skill the VLA already has in the same scene ("turn on the stove" is
half of "turn on the stove and put the moka pot on it"). Running that skill succeeds when the success predicate fires mid-way.

## Files

| file | API | what |
|---|---|---|
| `skills.py` | `scene_key(frame)`, `SkillIndex()` | 24×24 key of the first frame; index of the 40 trained instructions (`tools/retrieval/assets/trained_first_frames.npz`) |
| | `candidates(instr, key, index, extra)` | ranked plans: in-scene trained skills by goal-word coverage, pairs as sequences, experience-store plans |
| | `cf_candidates(instr, key, index)` | counterfactual-layout arms: another layout's wording + its recorded frames for the first 6 chunks |
| | `normalise`, `prune_oov` | dialect rules ('pick the' → 'pick up the'; drop an unknown modifier) |
| `seqprog.py` | `make(plan, adapters)`, `make_mux(plans, adapters)`, `write_program`, `write_mux` | skill-plan programs (a list of sub-instructions with switch rules); mux = one simulator process screens several plans |
| `skill_retrieval.py` | `adapt(env)` | the v4b procedure: retrieve → screen by successive halving → distil ≥ 5 wins → store in `tools/retrieval/assets/experience.jsonl` |

`library/adapt.py` (v9) uses `skill_retrieval` to generate teacher successes when no demonstration exists.

## Evidence (held-out, frozen VLA with the same 10-step replanning)

- 13 meta-train tasks: 17/130 → 82/130 (e.g. "put the moka pot on the stove" 1 → 10/10 via the trained composite).
- Counterfactual layout: spatial_task 0 0 → 10/10.
- Zero-episode signal: agreement with the scene's habit (empty instruction) predicts success (Spearman -0.56, E100).

**Caveat.** This is text-level reuse. From session 6 the operator requires the final program to act on weights/activations only,
so retrieval now only generates data for `tools/adapters`. Tasks no trained skill contains (frying pan, red mug) stay at frozen.

Write-up: [`skills/meta_learning.md`](../../skills/meta_learning.md).

## Run programs

| program | what | env |
|---|---|---|
| `run_place_bank.py` | the general swap entry, flattened place_bank v1–v8 (old versions: `experiments/2026-10-31_s4_place-memory/programs/`) | `BANK_MODE`, `KNOWN`, `MIN_SCORE`, `CF`, ... (see file) |
| `run_compose.py` | paraphrase × swapped layout: `run_canon` + `run_place_bank` | `COMPOSE_MODE` |

## Assets

`assets/experience.jsonl` (experience store of `skill_retrieval.py`), `assets/trained_first_frames.npz` (skill index frames).

## Sources

- Successive halving / Hyperband (Li et al., 2016): https://arxiv.org/abs/1603.06560 (added 2026-12-15).
- Own findings: E90-E101, session 5:
  [`experiments/2026-11-08_s5_meta-learning`](../../../experiments/2026-11-08_s5_meta-learning/README.md).

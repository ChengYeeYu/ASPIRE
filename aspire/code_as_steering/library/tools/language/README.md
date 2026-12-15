# tools/language: instruction rewrite and in-network word edits

**Problem it solves.** Paraphrased instructions (LIBERO-PRO `*_lan`) fail because words the fine-tuned VLM never saw (switch,
slide, sentence-initial "place", possessives) are represented like unrelated object nouns, so the action expert gets no verb
(E02, E15). Fix the words, either in the text or inside the network.

## Files

| file | API | what |
|---|---|---|
| `canon.py` | `canonical(instr, exclude=(suite, task), w, version)` | noisy-channel rewrite into the training dialect: argmax w·prior(c) + log P(x\|c) + log P(c\|x). Content words kept; only verb slots and function words change; the target's twin task is excluded from the dialect |
| | `Dialect(exclude)`, `possessive`, `frame_fill`, `coord_article`, `completions`, `snap_tail` | dialect n-gram model and general English rules used by the rewrite |
| | settings `SCORER["name"]`, `PRIOR["kind"]`, `MULTI` | scorer LM (SmolVLM2-500M default; Llama-2-7B for v4+), prior variant, multi-word handling |
| `edit.py` | `rank_one(W, k, v_target, C)`, `multi(W, K, V, C)`, `key_covariance(keys)` | the ROME / MEMIT edit that `lexedit.py` uses (was `steer/edit.py`) |
| `lexedit.py` | `align(x, c)`, `collect/fit(lab, obs, x, c, L)`, `apply_ctx(ctx, delta, L)` | ROME-style multi-pair closed-form edit of VLM layer L's `down_proj`: the unknown word's key writes the known word's value. Text unchanged |
| `residual.py` | `record`, `patch`, `add`, `install(ctx, spec)` | record / replace / add the VLM residual stream at chosen token positions (prefix pass) |

Assets (`assets/`): `trained_instructions.json`, `lan_instructions.json` (instruction lists per suite), `canon_cache.json`
(rewrite cache), `canon_devset.json` (24 own paraphrases to tune the rewrite).

## Evidence (held-out 20-49, frozen → program)

- `canon` (programs `canon_v5…v16`): goal_lan 7 1 → 29/30, goal_lan 0 11 → 26/30, all 10 spatial_lan tasks promoted (mostly
  0 → 19-27/30). Dev set: v5 20/24 exact.
- `lexedit` (program `run_lexedit.py`, was lexedit_live, fitted live on the first observation): goal_lan 7 1 → 29/30, goal_lan 9 15 → 26/30.
- in-network token deletion with stored facts (`run_lexfacts.py`, was lexfacts_mask): goal_lan 8 0 → 25/30.

**Limits.** Verbs only the twin task uses cannot be produced (goal_lan 5). Structural paraphrases (insertions, reorderings)
defeat `lexedit` (spatial_lan 1/5, goal_lan 0). Multi-layer edits do not beat layer 1 alone (E31). The verb correction is dense
(>256 neurons, E19): single-neuron pushes cannot write a word.

Used by: `run_canon.py` (via `auto.py`), `run_lexedit.py`, `run_lexfacts.py`, `tools/place_memory/run_compose.py`.
Write-up: [`skills/language.md`](../../skills/language.md).

## Run programs

| program | what | env |
|---|---|---|
| `run_canon.py` | canon rewrite, flattened v12–v16 (old versions: `experiments/2026-10-26_s1_language-and-swap/programs/`) | — |
| `run_lexedit.py` | layer-1 lexical edit fitted live on the first observation (text unchanged) | `LEX_LAYER` |
| `run_lexfacts.py` | stored word facts + pad deletion in the network (text unchanged) | — |

## Assets

`assets/canon_cache.json` (Llama rewrite cache), `trained_instructions.json`, `lan_instructions.json`, `canon_devset.json`;
`assets/edits/` (`facts.json` + rank-k edits `*.pt`, loaded by `run_lexfacts.py`).

## Sources

- ROME, rank-one model editing (Meng et al., 2022): https://arxiv.org/abs/2202.05262. `lexedit` applies its key → value edit.
- MEMIT, mass multi-pair editing (Meng et al., 2022): https://arxiv.org/abs/2210.07229 (the multi-pair solve).
- Noisy-channel prompting (Min et al., 2021): https://arxiv.org/abs/2108.04106 (the P(x|c) + P(c|x) scoring idea).
- Instruction rewriting for VLAs: see `skills/literature.md` §1.12. IGAR (instruction-grounding attention recalibration):
  https://arxiv.org/abs/2603.06001.
- Own findings: E02, E15, E16, E22 (where the verb enters the action expert; token deletion inside the network), session 1:
  [`experiments/2026-10-26_s1_language-and-swap`](../../../experiments/2026-10-26_s1_language-and-swap/README.md).

The ROME, MEMIT and noisy-channel links were added during the 2026-12-15 restructure; the others come from `skills/literature.md`.

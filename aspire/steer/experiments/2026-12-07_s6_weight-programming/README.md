# 2026-12-07_s6_weight-programming

Focus: internal-only rule, one demo: LoRA recipe, rank-one associations, bias vector. Experiments E102-E117. Reconstructed on 2026-12-15 from the agent's `notes/SUMMARY.md` and
`notes/JOURNAL.md` (the full journal of this session is [JOURNAL.md](JOURNAL.md)). Code of this session (program versions in
`programs/candidates/`, lab scripts in `notes/lab/`) is archived: [GitHub at 64f8ff6](https://github.com/jmCabrillana/ASPIRE/tree/64f8ff6301b6debb35d65ad6864ebc26a311e775/aspire/steer/library) and
`URECA/aspire_vla/archive/steer_library_exp0_20261215.tgz`. Held-out rows: `library/INDEX.md`.

(Written by the operator from JOURNAL E103-E117 and outputs/adapt/RESULTS.md; the agent stopped before writing it.)

## Held-out panel, 12 LIBERO-90 meta-train tasks (initial states 20-29, one demo, internal-only rule)
| method | data | change size | total /120 |
|---|---|---|---|
| frozen (10-step replanning) | - | - | 7 |
| demolora (baseline recipe) | 1 demo | rank-8 LoRA ~150k | 33 |
| s6_v8: replays + shuffled/batched recipe + practice | 1 demo + 12 replays + 8 practice | LoRA | **59** (wins 10/12) |
| s6_assoc1: instruction-keyed rank-one value edits, 8 odd expert v_proj (E112) | 1 demo | 2,560 numbers | 27 |
| s6_vec7: one bias vector after expert L7 (E116) | 1 demo | 720 numbers | 11 |
| s6_assocrep: association fitted on demo + replays (4 tasks) | 1 demo + 12 replays | 2,560 | 18/40 (= assoc1 on those tasks; v8 27/40) |
Per task (demolora / v8 / assoc1 / vec7): 0 10/4/9/0, 6 4/7/4/3, 9 5/6/3/0, 18 0/2/0/0, 27 0/1/0/0, 33 0/1/0/0 (frozen 2),
36 0/3/0/0, 47 2/8/1/0 (frozen 3), 57 2/8/3/3, 71 4/10/2/0, 74 6/6/5/5, 87 0/3/0/0.

## Findings
1. E110: the baseline LoRA recipe UNDERFITS beyond one episode; shuffled batches + lr 1e-3 fix it. v8's gain = better
   fine-tuning (data x recipe). Fair comparison needs demolora with the same recipe (not yet run).
2. E109: one demo replayed open-loop from other initial states succeeds often (LIBERO's start states vary little): a
   benchmark artefact used as data generation.
3. E112: a 2,560-number instruction-keyed rank-one association recovers 91% of the one-demo LoRA's gain offline and 27 vs 33
   in sim (about 80% of the gain over frozen); leaks to minimal-pair instructions (top/bottom drawer, red/white mug).
4. E112/E114: trained adapters mostly change how the expert READS THE IMAGES (wrist camera most), not the words. v8's adapter
   is massively redundant: any half (q or v, odd or even layers) or its rank-1 truncation keeps the effect; one layer does not.
5. E116: a one-demo task is partly a constant bias of the expert's middle (L7): one 720-number vector gives 62% of the
   gain offline but only 11/120 in sim; tasks 0 and 18 need a state-dependent (instruction-keyed) change.
6. Extra replayed data does not help the 2,560-number association (18/40 with or without), but helps a LoRA a lot: the
   programmed edit saturates at about one-demo fine-tuning level.
7. NEGATIVE, zero-shot: E113 predicted values (mean, ridge, kNN from the instruction key) HURT on new scenes and on new goals
   in known scenes; the values are scene-specific motion corrections, not verb or skill codes. E117 task arithmetic
   (scene x goal cells) does not beat frozen. No zero-shot weight programming yet.
8. One-demo methods damage tasks the frozen VLA partly solves (33, 47): a damage check is needed before entry.

## Next steps
- demolora with the E110 recipe (fair baseline for v8); meta-test evaluation (48 tasks) of demolora, v8, assoc1.
- Programmed edits with more capacity where needed (state-dependent keys, a few layers), keeping the size advantage.
- A damage gate: keep the frozen VLA where the edit lowers practice success.


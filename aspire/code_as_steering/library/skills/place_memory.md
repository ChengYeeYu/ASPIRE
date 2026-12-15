# Place memories: reusing layout adapters across layouts (session 4, E72-E79)

> Paths updated in the 2026-12-15 restructure. `notes/JOURNAL.md`, `notes/lab/*` and files marked (archived) are in the archive and on GitHub at commit 64f8ff6 (see `library/README.md`, History); the journal of each session is in `experiments/<date>_s<N>_*/JOURNAL.md`.

Evidence numbers refer to `notes/JOURNAL.md` (session 4) and `notes/lab/e7[2-9]*.py`.

## 1. A self-distilled layout adapter is a reusable place memory - if it is kept out of the pick
- The swap-2 adapter (self-distilled from 6 internal-controller successes, session 3) on spatial_swap 8, a layout it never saw
  whose plate stands where swap 2's does (different instruction, different pick bowl): attached from the start 1-2/10 dev;
  switched on only after the frozen VLA has grasped and lifted (held 20 steps) + descend assist: 13/20 dev, **22/30 held-out**
  (frozen 1/30) (E72, `xs8_pg.py`).
- WHY the ungated adapter fails (E77): the bowl slips during the lift in 7-9/10 episodes (frozen 0/10). The adapter carries a
  layout-specific CARRY-HEIGHT plan: on the foreign pick it plans the carry 10-14 cm lower and pulls sideways right after the
  grasp (on its own task it raises the carry). The lift is part of a memorised trajectory (state -> height plan), not a separate
  skill. Phase gating removes exactly this part. (Session 3: gating an adapter on its OWN task hurt - WHEN depends on what the
  entry encodes.)
- The same gated adapter on other layouts with the plate at that spot: swap 2 8/10, swap 5 2/10, swap 4 0/10, swap 0 1/10: the
  memory is a correction relative to a pick trajectory, so it lands 4-8 cm off for other picks -> needs a feedback correction (3).

## 2. Task-free retrieval from the policy's own vision features
- Memory = a plate pixel + the mean SigLIP patch feature (the policy's vision tower) of a 3x3-patch disc there. Live score =
  cosine at each memory's pixel. 82/82 frames right on all trained layouts and the swap layouts with a stored spot, incl. layouts
  never used for keys; unknown spots score <= 0.59 (threshold 0.65) (E73b, `place_keys.npy`, now `tools/place_memory/assets/place_keys_v2.npy`).
- Memories defined at the gripper's success end points instead of plate pixels confuse trained layouts (eef points are not plate
  centres) (E73). A linear per-patch 'plate probe' fails (labels hit bowls/box) (E74): location-keyed memories, not detectors.
- KNOWN vs NEW layout: the VLM-L2 un-pooled agentview key (E53/E56): own layout 0.75-0.86 vs new layouts with the same plate
  spot <= 0.73 -> threshold 0.76 (E75).
- SCENE GATE: the plate keys alone fire on 5/62 goal-suite frames (E79); max layout-key cosine to the stored spatial layouts:
  goal scenes <= 0.61, the spatial layouts the bank serves >= 0.64 -> gate 0.62 (E79b).

## 3. Plate search + feedback lever
- Sliding the mean plate key over all 3x3-patch discs finds the plate on trained, spot-A, swap 1 and swap 3 frames (E76);
  misses the far spot B and the plate on the stove. Backprojected at z 0.95 the plate pixel approximates the gripper's place point.
- After the transport, the E42 knob lever integrates 0.5 x (goal - hand), the gripper knob releases when settled: swap 0 0 -> 5/10
  dev, **9/30 held-out** (`place_bank2.py`). With a KNOWN layout's own adapter the lever hurts (its grasp holds the bowl ~7 cm
  off-centre: the eef goal is wrong for that grasp) -> lever only on the place-memory path.

## 4. Beyond the capture radius (spot B, ~26 cm): why levers stall, and the fix
- E81: offline the E42 endpoint knob is linear to +-40 cm. E81b: at the states where the closed-loop hand stalls, the knob moves
  the PLAN's end 17 cm past the goal, but the first 10 steps of the plan (the only ones executed) still pull back toward the
  memorised place point (+6 cm natural): the hand stops where pull and lever balance (commanded -30 cm -> ~-18 cm).
- E88: the near-term pull is anchored on PROPRIOCEPTION: at the stalled states, shifting the proprio input to the memorised place
  point turns the executed motion from -0.3 to -7.1 cm toward the goal (halfway: -4.3); the scene image does not anchor it.
- STALL BREAKER (`place_bank5.py`): executed-motion knobs (E49 x10/y10) when progress < 1.5 cm/chunk, executed-motion descent (z10)
  over the goal (the descent gate is shut far from memory). Alone: dev 7/40 but held-out 1/30 (swap 7).
- As a TEACHER it suffices: 3 successes -> adapter pmB1 -> its own successes -> pmB2 (13) -> pmB3 (39). Held-out: xb_pm2 swap 7
  19/30, swap 9 9/30; place_bank5 (pmB2, superseded and removed) swap 9 16/30; pb5_r3 (pmB3) swap 9 19/30 (program-carry hybrid 18/30 and 17/30).
- A chained curriculum from UNSUCCESSFUL lever-steered carries (`tools/train_chain.py (archived)`, `xb_chain1.py`) reached the B region but
  never contacted (0/10); a training-free imitation edit of one matrix (E85) from the same 3 successes: 1/10, 0/10.
- Known layouts: a lever toward the layout's STORED success point (includes that grasp's offset) helps where the plate-centre goal
  hurt: swap 4 dev 13/20 vs 8/20 (`place_bank6.py`, held-out pending).

## 5. Limits found
- Swaps 1, 3, 6 and goal_swap 8 fail at the PICK. E82/E84 (swap 1, object not moved): the scene image biases the early reach by
  ~3 cm, the policy then commits to it through its own state (+5 cm near the object; swapping in trained-layout images there no
  longer helps) and closes on air. goal_swap 8: the plate search works in goal scenes and the lever reaches the plate, but the
  grasp of the moved bowl is marginal.
- One round of learning from use (adapters from the bank's own 6 / 2 successes on swaps 8 / 0) did not improve dev success.

## 6. The consolidated entry (held-out, one program, no task id for the adapter choice)
`place_bank8.py` (auto.py): swap 0 11, 1 5, 2 26, 4 19, 5 15, 7 18, 8 16, 9 19 (/30) = 129/240 (frozen ~1/240); trained layouts not
harmed (place_bank / place_bank5: 25/30, 19/30, 26/30 vs frozen 16, 12, 25). Composition with the language entry on unseen
paraphrase x layout pairings: 12/30 (swap 8), 13/30 (swap 7). Open issue: on swap 8 v1 (no lever) had 23/30; the release lever
opening the gripper at the success position is a suspect (contact counts with the gripper closed) -> place_bank10 (no release lever).

## Entry
`auto.py` v2: *_swap -> `place_bank5.py` (E83 scene gate; spot-B memory) (scene gate -> plate spot -> known-layout adapter | phase-gated
place memory + lever | nothing) -> fallback `carry_handback4.py`. No task id is used to choose an adapter.

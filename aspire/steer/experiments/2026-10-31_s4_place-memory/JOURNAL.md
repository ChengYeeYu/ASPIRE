# SESSION 4 (2026-10-31 20:18-)
## 20:30 Layout map from first frames (tools: tracesum.py new; success end points of all saved dev successes): the plate stands at
three spots in the spatial_swap suite: A (raw agentview pixel ~(133, 70); swap 0, 2, 4, 5 AND 8), B (~(185, 128); swap 7, 9), and
elsewhere (1: front-right, 3: far right with the cabinet moved, 6: on the stove). Trained layouts: one spot T (~(195, 72)).
Success eef end points: swap 2/4 (0.09, 0.08), swap 0/5/8 (0.08, 0.00), swap 7/9 (-0.18, 0.25): contact succeeds anywhere the
held bowl overlaps the plate, the eef point depends on the grasp.
## E72 TRANSFER OF A LAYOUT ADAPTER TO A LAYOUT IT NEVER SAW: spatial_swap 8 (plate at spot A like swap 2; other instruction and
pick bowl). Eps 0-9, frozen 0/10:
  swap-2 adapter (kbdistil_swap2_expert) from the start 1/10; pooled multi4 adapter 1/10; swap-2 adapter + descend assist 2/10.
  Diagnosis (gripper qpos after the grasp; a held bowl keeps q ~0.002, a lost one falls to < 0.0012): frozen VLA loses the bowl
  in 0/10 (it keeps the grasp, then carries to the old plate spot); with the foreign adapter the bowl SLIPS DURING THE LIFT in
  9/10, 8/10, 7/10. The adapter (trained on swap-2's pick of another bowl) disturbs this pick's grasp-and-lift.
  PHASE-GATED (adapter_pg.py: adapter switched on only after the frozen VLA has held the bowl for 20 steps = lifted) + descend:
  eps 0-9 6/10, eps 10-19 7/10 (xs8_pg.py). VERIFIED held-out 22/30 vs frozen 1/30 (v101).
  => an adapter self-distilled on one layout is a reusable PLACE MEMORY for another layout with the same destination, once it is
  kept out of the pick (WHEN depends on what the entry encodes: session 3 found the opposite for an adapter on its own task).
  Same gated swap-2 adapter on the other spot-A layouts (eps 10-19): swap 2 8/10 (ungated own 9/10), swap 5 2/10, swap 4 0/10
  (drops when switched on during the drawer extraction, or descends 6-8 cm off), swap 0 1/10 (descends 4-8 cm beyond the plate).
## E73/E73b TASK-FREE PLATE-LOCATION RETRIEVAL (lab/e73b_place_keys_px.py; keys library/adapters/place_keys.npy): memory = a plate
pixel + the policy's own SigLIP patch features in a 3x3-patch disc there (from 2-3 source frames). Live score = cosine of the
disc features at each memory's pixel to its key. With memories at the gripper's success end points (E73) trained layouts were
confused with A (eef end points are not plate centres); with plate pixels read off the frames (E73b, T/A/B): 82/82 frames right
on all 10 trained layouts and swaps 0, 2, 4, 5, 7, 8, 9 (eps 2-7; keys from trained 0/2/5, swap 2/5/7 ep 0 only), margins 0.1-0.66;
on unknown spots (1, 3, 6) the best non-T score is <= 0.59 (true A/B >= 0.62-0.88) -> threshold 0.65 = 'no memory'.
E74 (negative): a linear 'plate' probe on single SigLIP patches with labels from one seed patch + region growing: labels hit
bowls/cookie box/table (as E33); localisation useless. Per-patch features do not isolate the plate; location-keyed memories do.
## E75 KNOWN vs NEW LAYOUT (lab/e75_layout_novelty.py): the swap_bank VLM-L2 un-pooled agentview key: own-layout cosine 0.75-0.86
(swap 2 0.745-0.80, 4 0.79-0.81, 5 0.82-0.86) vs new layouts with the same plate spot <= 0.73 (swap 8 0.70-0.75 to swap 2, swap 0
0.69-0.71) -> threshold 0.76.
## 21:50 place_bank.py = ONE GENERAL ENTRY (no task id): plate spot (E73b) -> T: frozen; A/B: known layout (E75) -> its own adapter
(whole trajectory) + descend, else the spot's place-memory adapter phase-gated (E72) + descend. Dev eps 10-19, every retrieval
decision correct (logged): swap 8 (new) 6/10, swap 2 8/10 (known), swap 5 4/10 (known, r3 adapter), swap 4 4/10 (known),
swap 0 0/10 (new: place memory overshoots), TRAINED spatial 8 9/10 (T -> untouched). VERIFY requested: swap 8, swap 4, trained 8.
## 21:30 VERIFIED (held-out, frozen in brackets): place_bank swap 8 23/30 (1/30; layout never used for any entry), swap 4 13/30
(0/30; previous best 11/30 carry_handback2, 10/30 adapters), TRAINED spatial 8 25/30 (16/30: the bank chose 'no intervention'
in every episode; the gain is the 10-step re-planning of the program vs the frozen default, not an adapter -> 'no harm').
## 21:40 place_bank2.py = place_bank + E76 PLATE SEARCH + FEEDBACK LEVER on the place-memory path. E76 (lab/e76_plate_search.py):
sliding the mean plate key over all 3x3-patch discs finds the plate on trained layouts (4-12 px), spot-A layouts (2-15 px) and,
visually, swap 1 and swap 3 (new spots); it misses the far spot B (28-56 px) and the plate on the stove (swap 6). The plate pixel
backprojected at z 0.95 approximates the gripper's success point (A: (0.092, 0.014) vs measured (0.08, 0.00); swap 1: (0.147, -0.068)
vs its one success (0.162, -0.047)). After the transport the 8-knob lever integrates 0.5 x (goal - hand) and the gripper knob
releases when the hand settles within 3 cm. Dev eps 10-19: swap 0 0/10 -> 5/10, swap 8 6/10 -> 7/10; on the KNOWN-layout path the
lever hurts (swap 4 4/10 -> 1/10: that grasp holds the bowl ~7 cm off-centre, so the eef goal is wrong) -> lever only on the
place-memory / new-spot paths; swap 2 7/10, swap 5 4/10 unchanged. VERIFY requested on swap 0.
## 21:45 SPOT B (swaps 7/9) with the lever toward the memory goal (xb_lever.py): the lever SATURATES: commanded -30 cm moves the
hand ~-18 cm, 4-9 cm short (swap 7 0/10, swap 9 1/10). Swap-7 adapters (rawhybrid, vdistil) phase-gated on swap 9: 0/10 (they carry
to the trained spot). CHAINED CURRICULUM (tools/train_chain.py: adapter from 9 UNSUCCESSFUL lever-steered carries cut where the
bowl came closest to the goal, 173 chunks; round 2 = that adapter phase-gated + lever, xb_chain1.py): the held bowl now reaches
the B region (e.g. (-0.21, 0.275), (-0.23, 0.248)) but 0/10 contacts; final frames: the bowl hangs beside the plate (the plate sits
behind the arm and may be pushed). Parked; swaps 7/9 keep carry_handback4 (17-18/30).
## 21:55 swaps 1 and 3 with place_bank3 (= v2 + true-hold criterion q > 0.0015; v1/v2 counted a grasp closed on nothing (q ~0.0007)
as holding and switched the memory on) and the nearest-memory start: both fail at the PICK: swap 1 the frozen VLA's own grasp of
this bowl slips during its lift in 8/10 (trained layout baseline only 5/10), swap 3 (bowl on the moved cookie box) rarely grasps.
The place half works (ep 7: held bowl at (0.163, -0.105) near the searched goal). Pick retargeting needed (session-3 reach knobs).
## E77 WHY A FOREIGN ADAPTER MAKES THE BOWL SLIP (lab/e77_lift_slip.py; frozen10.py recordings of swap 8 with 10-step re-planning,
8 eps, chunks right after the grasp; predicted chunk without -> with the swap-2 adapter):
  swap 8 (foreign):  chunk+1 planned 50-step height z +5.1 -> -5.2 cm, chunk+2 +2.7 -> -11.0, chunk+3 +1.1 -> -9.3; executed 10-step
                     lift z10 unchanged (+5.4 -> +5.2); lateral y10 -5.8 -> -7.0 (faster sideways).
  swap 2 (own data): chunk+0 z +3.5 -> +7.5, chunk+1 -1.0 -> +3.7 (the adapter RAISES the carry there).
=> the self-distilled adapter carries a layout-specific CARRY-HEIGHT plan, not only a destination: on another pick it plans a
carry 10-14 cm lower and pulls sideways right after the grasp, so the bowl is dragged and slips. Phase gating (switch on after the
lift) removes exactly this part. Cause of 'grasp-keeping breaks far from memory' for adapters: the lift is part of a memorised
trajectory (state -> height plan), not an independent skill.
## 21:50 VERIFIED place_bank2 spatial_swap 0: held-out 9/30 vs frozen 0/30 (v106; previous best carry_handback4 8/30, program carry).
## 22:00 ONE ROUND OF LEARNING FROM USE (place_bank4.py, E78 keys bank_keys_v2.pt): place_bank2 run on its two new layouts (dev eps
0-9, --save-obs): swap 8 6/10, swap 0 2/10; adapters distilled from those successes (pb_swap8: 6 eps / 83 chunks; pb_swap0: 2 / 30)
and the layouts added as KNOWN. Eps 10-19: swap 8 7/10 (= v2 7/10), swap 0 0/10 (v2 5/10); own adapter on the gated+lever path
(pb4_sg.py) 6/10 and 0/10. => no gain from one round with few successes (2 successes are too few on swap 0, as E51); the general
place-memory path stays the entry for these layouts.
## 22:10 auto.py v2 (retrieval instead of the task-id registry; old = auto_v1_registry.py): *_swap -> place_bank2 decides from the
first frame; no adapter -> carry_handback4 fallback. E79: the plate keys alone fire on 5/62 goal-suite frames -> E79b SCENE GATE in
place_bank2 (max VLM-L2 layout-key cosine to the stored spatial layouts: goal scenes <= 0.61, spatial layouts the bank serves
>= 0.64; gate 0.62). Checked: swap 8 -> place memory, swap 7 / swap 3 / goal_swap 9 -> fallback. PANEL (dev eps 0-4) s4_auto2
42/80 (v092 41, frozen 5); panel2 (swap 4/5/9) 1/2/3 of 5.
## 22:20 E80 (lab/e80_natural_place.py): the frozen plan's 50-step endpoint reaches the actual place point only ~40-50 steps after
the grasp, and on swap 8 the frozen place point is already pulled by the image -> no reliable 'bowl-in-hand offset' from the
frozen plan. (Motivation: on swap 2/4 the plate-centre goal is wrong by the grasp offset, ~6-7 cm.)
## 22:25 Training-free pipeline (cf_pg.py / cf_lever_swap2.py: E71 closed-form edit, phase-gated, + plate-search lever + descend):
swap 2 (own layout) gated 2/10 = ungated 2/10 (no slips with the edit; it lands 3-5 cm past the plate), + lever 1/10; transfer to
swap 8 2/10, swap 0 2/10 (adapter place memory 7/10, 5/10). The closed-form edit transfers weakly.
## E81 LEVER SATURATION IS NOT IN THE INTERFACE (lab/e81_lever_saturation.py): offline, the E42 x/y knobs move the planned 50-step
endpoint linearly up to +-40 cm (commanded -30 -> -31.3 cm) on holding obs. E81b (lab/e81b_stall_states.py) at the STALLED
states of the spot-B lever runs (hand 5-9 cm short): with the knob at -30 cm the plan ENDS 17 cm past the goal, yet the first 10
steps of the plan (the only ones executed) move -0.3 cm (natural: +6 cm back toward the memorised place point). => beyond the
capture radius the near-term part of every plan is a pull back toward memory; an endpoint lever moves the end of the plan, not
its beginning; the hand stalls where the two balance. Fix = executed-motion knobs (E49).
## 22:45 STALL BREAKER (place_bank5.py; xb_early.py on spot B: no adapter): endpoint lever + executed-motion x10/y10 knobs
(0.7 x error, <= 4 cm/chunk) when progress toward the goal < 1.5 cm/chunk + executed-motion descent z10 -4 cm when over the goal
(the descent gate is shut there, E61). Swap 7 dev 3/10, 3/10, 1/10, 0/10 across runs (high variance), swap 9 2/10, 0/10, 2/10;
VERIFIED swap 7 held-out 1/30 (not promoted): the adapter-free internal controller is not enough.
SELF-DISTILLED SPOT-B PLACE MEMORY (session-3 recipe on a new teacher): pmB1 from 3 xb_early successes (1 swap 7, 2 swap 9) ->
xb_pm.py (place_bank5 + pmB1 phase-gated): swap 7 eps 10-19 4/10 (clean) and 3/10 on 0-9; swap 9 eps 0-9 1/10 (clean), 10-19 5/10
and 3/10 (in-sample eps). ROUND 2: pmB2 from 13 successes (3 teacher + 10 student) -> xb_pm2.py: swap 7 7/10, swap 9 5/10 (dev
eps 0-9, partly in-sample). VERIFY requested on swaps 7 and 9 (hybrid carry_handback4: 18/30, 17/30; frozen 0/30).
## 23:05 E82 WHY THE VLA'S OWN GRASP FAILS ON spatial_swap 1 (frozen10 recordings, eps 0-9; lab/e82_reach_drift.py): trained
spatial 1: 9/10, bowl held ~50 steps, lifted 16-18 cm; swap 1: 0/10, the gripper closes on AIR in 10/10 (q < 0.0015 within 5-10
steps, no lift). The pick bowl did not move, but the reach stops short: gripper-closing point x -0.104 vs -0.182 (trained), z +2 cm.
The planned grasp point (lowest point of each plan) is biased ~+3-4 cm in x from the first chunk and drifts a further ~5 cm as the
hand approaches. => second mechanism of 'grasp breaks far from memory': objects moved ELSEWHERE in the scene pull the reach off an
object that did not move (image-driven reach bias that grows near the target, presumably through the wrist view). Not fixed.
## 23:10 COMPOSITION OF TWO GENERAL ENTRIES (compose_lan_bank.py; paraphrase of spatial_lan 8 'pick the bowl beside the plate and put
it on plate' on the spatial_swap 8 layout: neither the layout nor the pairing was used by any entry), eps 10-19: paraphrase only
0/10, canon rewrite only 0/10, canon + place_bank2 7/10 (= bank with the original wording 7/10; the rewrite recovers the trained
wording exactly). VERIFY requested.
## 23:10 VERIFIED xb_pm2 spatial_swap 7: held-out 19/30 vs frozen 0/30 (v113, PROMOTED; carry_handback4 hybrid 18/30). FIRST
internal solution beyond the capture radius at spot B (~26 cm from the memorised place point): adapter-free stall-breaker
controller (held-out 1/30 alone) -> 3 successes -> student pmB1 -> +10 own successes -> pmB2 (13), phase-gated, + lever + stall
breaker. As in session 3 (E50), the self-distilled student far exceeds its internal teacher (19/30 vs 1/30).
## 23:45 VERIFIED: xb_pm2 swap 9 9/30 (v114); compose_lan_bank swap 8 (paraphrase x layout never used; canon + place_bank2) 12/30 vs
frozen 1/30 (v116, PROMOTED; the bank with the original wording 23/30 (v1)); place_bank5 (E83 scene gate over all known layouts,
spot-B memory pmB2, stall breaker only for goals > 20 cm from the trained spot) swap 9 16/30 (v117; hybrid 17/30).
auto.py now dispatches swaps to place_bank5 (fallback carry_handback4). steerlib/placemem.py packages the retrieval functions.
## 23:45 ROUND 3 FROM USE: v5 dev eps 0-19 (--save-obs): swap 7 13/20, swap 9 13/20, swap 8 11/20, swap 0 7/20. pmB3 (39 B successes,
600 steps), pmA1 (18 successes of swaps 0 + 8 = the two layouts no adapter was trained on; 500 steps) -> pb5_r3.py: swap 0 6/20,
swap 9 11/20 (in-sample, = v5). VERIFY requested on swaps 0 and 9 (dev does not separate versions).
## 00:00 goal_lan 3 (open_knob_place.py + OUT = -0.04 / -0.07 deeper into the drawer, okp_out04/07.py), eps 0-4: 0/5, 0/5; the
VLA's carry now releases early, 8-10 cm short of the target (release at t 222-265). Line closed again for this session.
## 00:00 HELD-OUT TABLE for the ONE general entry (place_bank5 = auto.py's swap path) requested: swaps 0, 2, 4, 5, 7, 8 (+ 9 done:
16/30) and TRAINED spatial 4 and 7 (no-harm checks; spatial 4 shares its instruction with a known swap adapter).
## 00:10 swap 6 (plate moved onto the stove): frozen10 eps 0-5: the VLA grasps ~6 cm off its trained pick point and loses the bowl
within 25-80 steps in 5/6 -> another pick problem (as swaps 1, 3), not a place problem. Parked.
## E84 SOURCE OF THE REACH BIAS (lab/e84_reach_bias_source.py, swap 1 frozen10, planned grasp point = lowest point of the plan):
chunks 0-2: real images (-0.133, 0.261), agentview replaced by the trained layout's frame (-0.159, 0.271), wrist replaced (-0.136),
both (-0.161) (trained layout's own plan ~(-0.168)): the SCENE camera starts the bias. Last 4 chunks before the grasp: real
(-0.095, 0.329), trained agentview (-0.107), trained wrist (-0.075), both (-0.067) (trained grasp -0.188): near the object the bias
is carried by the off-course hand STATE, images no longer correct it. => reach errors on these layouts are a small image-driven
bias at the start that the policy then commits to through its own state (self-reinforcing), not a late perceptual pull.
## 00:15 ablation VERIFYs requested (paper target 2): xs8_s2ad_desc (place memory UNGATED + descend) on swap 8 vs xs8_pg 22/30;
place_bank (no lever) on swap 0 vs place_bank2 9/30.
## E85 TRAINING-FREE IMITATION EDIT (lab/e85_closed_form_imitation.py): closed-form min-norm edit of expert L11 v_proj fitted so the
frozen VLA's predicted chunk reproduces what a teacher EXECUTED (x10, y10, z10 + 50-step x, y) on the holding chunks of 3 successes
of the adapter-free spot-B controller (reach chunks: no change). 1 GN step (LAM 1e-3): |dW|/|W| 1.46, linearisation overshoots;
3 GN steps (LAM 3e-2): training residual x10 2.40 -> 0.51 cm, x50 9.81 -> 0.62 cm, |dW|/|W| 0.96 (composite B_cf_imit). In the bank as
the spot-B place memory (xb_cf.py, place_bank5 with PLACE_B=cf:...; composites now apply through the LoRA-wrapped weights):
swap 7 1/10, swap 9 0/10 (eps 0-9; adapter pmB1 from the same 3 successes 3/10, 1/10): holds, reaches the B region, does not come
down. The closed-form one-matrix edit stays well below a trained adapter even when fit to executed motion.
## 00:50 VERIFIED round 3 (pb5_r3: pmA1 from 18 bank successes on swaps 0+8, pmB3 from 39 B successes): swap 9 19/30 (best: v5 with
pmB2 16/30, xb_pm2 9/30, hybrid 17/30), swap 0 7/30 (v2 with the swap-2 memory 9/30). Spot-B memory improves with rounds of own
data (3 -> 13 -> 39 successes: swap 9 held-out 9 -> 16 -> 19/30); the pooled spot-A memory does not beat the transferred swap-2 one.
## 00:55 goal_swap 8 ('put the bowl on the plate'; plate moved ~21 cm from the trained place point, bowl moved 4-13 cm). E76 plate
search FINDS the plate in goal scenes (trained goal 8, goal_swap 8/1/2: right on all frames checked) -> gs_lever.py (place_bank5
NOMEM: no stored memory, lever + stall breaker toward the searched plate; LEVER_EARLY: lever from the lift + gripper knob +1 keeps
the grasp closed until 5 cm from the goal, because the memorised place point opens the release gate). Without LEVER_EARLY 0/20
(the VLA releases at the OLD plate spot before the lever engages); with it 1/20: the hand now reaches the found plate (errors
<= 2-4 cm), but the GRASP is marginal (gripper q 0.0016 -> 0.0009 within 10 steps: the VLA catches the moved bowl's edge).
goal_swap 8 = pick retargeting (session-3 reach knobs need the tracked pick offset) + place beyond the capture radius. Parked.
## (clock correction: entries stamped 00:50/00:55 above were written at ~00:10-00:15; earlier ones since 23:45 drift similarly)
## 00:30 place_bank6.py = v5 + LEVER ON THE KNOWN-LAYOUT PATH toward that layout's STORED SUCCESS POINT (mean gripper end point of its
dev successes: swap 2 (0.094, 0.081) n=28, swap 4 (0.080, 0.091) n=22, swap 5 (0.079, -0.010) n=40; it contains the grasp offset of
that pick, which the plate-centre goal lacked: swap 4 4/10 -> 1/10 in v2). Dev: swap 4 eps 10-19 7/10 (v1 path 4/10), eps 0-9 6/10
vs v5 4/10 (paired); swap 5 eps 10-19 5/10 (v1 4/10). VERIFY requested on swaps 4 and 5.
## 00:35 VERIFIED no-harm of the general entry on TRAINED layouts: place_bank5 libero_spatial 4 19/30 (frozen 12/30), spatial 7
26/30 (25/30).
## 00:40 PICK FIX BY A COUNTERFACTUAL SCENE (cf_reach.py; from E84): for the first CF_K reach chunks the policy sees the agentview
frame of a TRAINED layout at the same chunk index (library/references/reach_frames.npz: frozen10 recordings of trained spatial
0-9, ep 0) instead of the real one; wrist image and state stay real. spatial_swap 1, eps 0-9, bowl HELD > 100 steps:
frozen 0/10 (closes on air) | trained frame retrieved by scene key (E83 keys, trained only) K=3 2/10, K=6 2/10 (retrieval picked
trained 0/8/1: the key does not identify the layout of the same instruction) | trained frame of the layout trained with the SAME
instruction (BY_INSTR: exact match in the trained instruction list) K=3 6/10, K=6 10/10, grasp point x -0.18 = trained grasp.
=> a few chunks of the remembered scene cancel the early reach bias, and the self-reinforcing state does the rest correctly.
pick_place.py (cf_reach K=6 + place_bank5: new spot, nearest memory A + lever + stall breaker): swap 1 3/20 (frozen 0): the bowl
reaches the plate region but hovers 3-5 cm off and ~4 cm high.
E86 GROWING THE MEMORY STORE (lab/e86_add_memory_c.py): spot C = swap 1's plate pixel (search) with a plain key fires on every
layout (0.82-0.93: the disc there is mostly table); CONTRASTIVE key (minus the mean feature at that pixel over trained layouts):
swap 1 0.53-0.73 vs every other layout <= 0.31 (place_keys_v2.npy). place_bank7.py (= v6 + contrastive memories, C -> pmC1 from 2
successes) in pick_place7.py: 4/20; round 2 (pmC2, 3 successes) 2/20. Too few successes to bootstrap (cf. spot B started from
a 3-success teacher but its successes came faster). VERIFY requested for pick_place7 on swap 1.
## 01:05 VERIFIED: place_bank (v1, NO lever) swap 0 0/30 vs place_bank2 (lever toward the found plate) 9/30 and place_bank5 8/30:
held-out ablation of the feedback lever on a new layout. place_bank5 swap 2 22/30 (the swap-2 adapter alone 28/30, swap_bank 22/30:
the descend assist of the bank costs on its own layout?).
## 01:10 cf_reach (BY_INSTR, K=6) on the other pick failures, eps 0-9, held > 100 steps: swap 6 4/10 (frozen ~1/6; grasp point moves
toward the trained one), swap 3 0/10 (its bowl really moved with the cookie box: the remembered scene sends the hand to the old spot).
## 01:20 DOWN_R (radius of the executed-motion descent) 3 -> 5 cm (plate contact anywhere counts): swap 1 pick_place7 6/20 (vs 4/20,
2/20, 3/20 for the variants above; VERIFY switched to pick_place7d), swap 7 bank 8/10 vs 7/10 (no harm).
## 01:30 place_bank8.py = CONSOLIDATED GENERAL SWAP ENTRY (auto.py now dispatches swaps to it): v7 + DOWN_R 5 cm + pmB3 + the
counterfactual reach REPLAYED ONLY for memories learned with it (spot C). With the reach fix on every layout swap 8 fell to 3/10 and
5/10 (vs 7/10 without, pb8_nocf): the VLA's own grasp was fine there and the remembered scene costs. Dev eps 10-19: swap 2 9/10,
swap 4 9/10, swap 9 5/10, swap 8 6/10, swap 1 4/10. VERIFY requested on swaps 1, 0, 8.
## E87 THE PLACE MEMORY IS (MOSTLY) LANGUAGE-FREE ONCE HOLDING (lab/e87_memory_language.py; frozen10 swap-8 recordings; swap-2
memory on - off, predicted 50-step endpoint, mean |shift|): HOLDING chunks (30 obs): own instruction (task 8) 10.2 cm, the adapter's
training instruction (task 2) 12.1, EMPTY instruction 11.2, another spatial instruction (task 5) 6.3, a goal-suite instruction 7.0.
REACH chunks: 3.4-4.7 cm under every instruction. => after the grasp the memory is read from image + state (an empty instruction
gives ~the full shift); an explicit other instruction partly competes with it (its own destination plan, cf. E52 'halved'). This is
why one layout's memory transfers to another task's instruction (E72) once it is switched on after the lift.
## 01:50 swap 6 teacher (s6_teacher.py: plate on the stove, goal-only memory D read off a dev frame (pixel (92, 142) -> (-0.204,
-0.124) at z 0.98, ~42 cm from the trained spot), counterfactual reach + lever + stall breaker): 0/20. Grasps now hold in most eps;
the hand reaches the goal's x but stays 20-35 cm short in y. ~40 cm is beyond what the stall breaker covers (spot B ~26 cm works).
## E88 THE NEAR-TERM PULL IS ANCHORED ON PROPRIOCEPTION (lab/e88_pull_source.py; 11 stalled spot-B states of xb_lever swap 7, endpoint
knob x -30 cm on; executed 10-step motion): real inputs dx -0.3 cm; proprio eef shifted to the memorised place point (trained
spatial 7 reference) -7.1 cm; shifted halfway -4.3 cm; scene image replaced by the trained layout's late frame +0.1 cm (no help);
planned descent ~-8 to -9 cm in all. => the first steps of each plan go from where the policy BELIEVES the hand is back toward its
memorised place point; the image does not anchor it. This unifies E61 (descent gate opens near the memorised point in proprio
space), E81b (the endpoint lever cannot overcome the near-term pull) and why the hybrids' virtual frame (state shift) works at the
hand-back: beyond the capture radius the controlling variable is the proprio state relative to memory. (Not closed-loop tested as a
lever: needs the memorised place point, i.e. a reference; the executed-motion knobs reach the same effect without it.)
## 01:55 E88 in closed loop (xb_proprio.py, mechanism check with the twin reference; spot B, no adapter, endpoint lever + proprio
shift FRAC x (memorised place - hand) from the lift until 5 cm from the goal): FRAC 0.5 0/10, 1.0 0/10. The shift moves the hand but
ALSO opens the descent gate at once (E61: the policy believes it is near its place point): the bowl is lowered to table height
mid-transport (z 0.92) and dragged, overshooting in y. Proprio is the anchor of both the pull and the descent decision, so it cannot
be used to remove one without the other; the executed-motion knobs act on the motion alone.
## 02:00 VERIFIED place_bank5 swap 8 13/30 (v1 place_bank 23/30, xs8_pg 22/30; compose_lan_bank (v2-based) 12/30): the plate-search
lever HURTS where the transferred memory already lands (~3 cm from the plate-centre goal) while it HELPS where it overshoots
(swap 0: 0 -> 9/30). place_bank9.py = v8 + 5 cm DEADBAND on the lever, no release lever: dev swap 8 9/20, swap 0 8/20 (v5 11/20,
7/20). VERIFY requested on swaps 8 and 0 (with v8's pending runs: v1 / v5 / v8 / v9 on the same held-out states).
## 02:05 VERIFIED GATING ABLATION (paper target 2): swap-2 place memory on swap 8 attached from the start (+ descend) held-out 4/30
(n.s. vs frozen 1/30) vs switched on after the lift (xs8_pg) 22/30. WHEN the reused memory acts decides between 13% and 73%.
## 02:15 COMPOSITION AT SPOT B (compose_lan_bank8.py: canon_v16 + place_bank8; spatial_lan 7 paraphrase 'lift bowl from stove and set on
plate' on the spatial_swap 7 layout, a pairing never used): dev eps 0-9 6/10, 10-19 6/10 (canon recovers the trained wording; the
bank retrieves spot B -> pmB3 + lever + stall breaker). VERIFY requested.
## 02:15 queue trimmed: place_bank6 (swaps 4/5) and pick_place7d (swap 1) requests removed (contained in place_bank8); place_bank8 swaps 5, 7 added.
## 02:30 WHEN dose-response of the place-memory gate (xs8_pg_h10/h35.py, swap 8 dev eps 0-19): switched on after 10 held steps 12/20,
20 steps 13/20 (xs8_pg), 35 steps 13/20; from the start 1-2/10 dev, 4/30 held-out. Any time after the grasp is established works;
before it (during the grasp and the first lift) it fails.
## 02:35 VERIFIED: place_bank8 swap 0 11/30 (best for swap 0; v2 9, v5 8), swap 1 5/30 (p 0.026, PROMOTED: FIRST held-out result on
swap 1, via the counterfactual-scene reach + learned spot C), swap 2 26/30 (v5 22/30; known-layout lever toward the stored success
point); place_bank9 (5 cm lever deadband) swap 0 4/30: the small lever corrections matter on swap 0.
## 02:45 VERIFIED: place_bank8 swap 4 19/30 (best ever; v1 13/30, v5 11/30: the known-layout lever toward the stored success point), swap 5 15/30 (r3 adapter alone 18/30, v5 16/30).
## 02:55 VERIFIED compose_lan_bank8 (spatial_lan 7 paraphrase x spatial_swap 7 layout, canon + place_bank8) 13/30 vs frozen 0/30.
## 03:08 VERIFIED place_bank8 swap 9 19/30. ONE general entry (place_bank8, auto.py): swaps 0 11, 1 5, 2 26, 4 19, 5 15, 7 18, 8 16, 9 19 = 129/240 held-out (frozen ~1/240).
## 03:15 SWAP-8 REGRESSION (v1 23/30 -> v8 16/30 held-out): paired dev eps 0-19 v1 13/20, v8 11/20; of the 10 episodes where they
differ, v8's failures had the RELEASE LEVER fire in 4 (ep 0 ends at v1's success position, gripper opened: LIBERO counts contact
with the gripper closed, E54) and drifted/hovered otherwise. place_bank10.py = v8 without the release lever (REL_DOSE 0): dev swap 8
12/20, swap 0 6/20 (n.s.). VERIFY requested on swaps 8 and 0.
## 03:30 VERIFIED place_bank10 (v8 without the release lever): swap 0 10/30 (v8 11), swap 8 10/30 (v8 16). The release lever is NOT
the cause of the swap-8 regression. Held-out on swap 8 across versions: WITHOUT the plate-search lever on the place-memory path
22/30 (xs8_pg), 23/30 (place_bank v1); WITH it 12 (compose, v2), 13 (v5), 16 (v8), 9 (v9 deadband), 10 (v10). On swap 0 the lever is
needed (0/30 without, 8-11/30 with). OPEN: a state-based rule deciding when the found-plate lever should act (e.g. only if the hand
stalls > X cm from the goal after the memory's own descent attempt), then one entry for both. auto.py stays on place_bank8.
## 03:38 place_bank11 (found-plate lever only after the memory's own placing attempt stalled): dev swap 8 13/20 (= v1), swap 0 1/20
(= v1: on swap 0 the memory overshoots WITHOUT stalling, so the lever never engages). Not a fix; not verified. A discriminating
signal must tell 'landing on the plate' from 'overshooting' - candidates: the wrist view at the descent (plate under the bowl?) or
the distance between the memory's planned end point and the found plate before the descent.

## 03:40 END OF SESSION 4 STATE (read notes/SUMMARY.md session-4 block first; synthesis in knowledge/place_memory.md; ledger
discoveries.md #38-50; recipe knowledge/recipes.md 'Swapped layouts, session 4').
- Entry: auto.py v2 -> *_swap: place_bank8.py (no task-id adapter registry; retrieval from the policy's own activations), held-out
  129/240 over spatial swaps 0, 1, 2, 4, 5, 7, 8, 9 (frozen ~1/240); *_lan: canon_v16 unchanged.
- Best per task (held-out /30): swap 0 11 (v8), 1 5 (v8), 2 28 (session-3 adapter), 4 19 (v8), 5 18 (r3 adapter), 7 19 (xb_pm2),
  8 23 (place_bank v1), 9 19 (v8, pb5_r3). Held-out curve 551/810 over 27 tasks (frozen 120/810).
- Mechanisms: E72/E77/E87 place memories (phase gating, carry-height plan, language-free once holding); E81/E81b/E88 the pull to
  memory is in the executed steps and anchored on proprio; E82/E84 reach bias started by the scene image and committed via state.
- Nothing of mine is running; no VERIFY files pending.
## 03:40 PANEL s4_v8 (auto.py -> place_bank8, dev eps 0-4): 42/80 (s4_auto2 42, v092 41, frozen 5); spatial_swap 1 2/5 (first non-zero on the panel); panel2 swap 4/5/9: 2/2/4 of 5 (v080 3/2/3).
## E89 (lab/e89_lever_need.py; place_bank5 recordings, swap-2 memory attached, holding chunks before the descent): distance of the
memory's planned 50-step end point to the found plate goal (min / median over 4 chunks): swap 8 (memory lands, lever hurts)
2.4-10.8 / 6.8-11.8 cm, successes at 6-11 cm; swap 0 (memory overshoots, lever needed) 1.2-6.8 / 3.2-14 cm. => on swap 8 the
memory's correct placement is ~7 cm from the plate CENTRE in gripper coordinates (this grasp holds the bowl off-centre), so the
plate-centre eef goal drags a correct placement off; on swap 0 the plan is close but the executed carry overshoots. The planned-end
distance is not the switch; the gripper goal needs the bowl-in-hand offset (cf. E80, place_bank6's stored success points). Next:
estimate the offset from the wrist view or from the grasp (eef vs pick-object position at the grasp).


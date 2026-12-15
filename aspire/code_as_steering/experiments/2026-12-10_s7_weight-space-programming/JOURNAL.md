# SESSION 7 (2026-12-10) WEIGHT-SPACE PROGRAMMING - compile the internal controller, remove the failure direction
## E118 WHAT THE EXPERT CAN READ FOR THE COMPILED CONTROLLER (lab/e118_capture.py, e118_probe.py; 139 episodes, 2399 chunks:
dest_swap_kb swaps 0/2/4/5/7/9 + frozen spatial 0-9 and swaps; expert MLP inputs at L0/1/2/4/8, token-mean):
 holding AUC 0.97 (L0) - 0.99 (L1+); eef xy R2 0.95 (L0), 0.99 (L1+); PLATE DISPLACEMENT (tracker delta) leave-layout-out R2 < 0
 at every layer; teacher command (when on) R2 0.6/0.3 by episode only. => the expert does not carry where the plate is.
## E119 A PROGRAMMED HEAD COULD SEE THE PLATE, NOT WHERE IT IS (lab/e119_kv_read.py, e119_probe.py; inputs of the odd expert
layers' own k_proj/v_proj = the VLM's post-RoPE prefix keys and values, 64 agentview tokens, 407 frames):
 plate-token detection from keys, leave-layout-out AUC 0.98 (L1), 0.976 (L3), 0.975 (L5); argmax token on the plate 79%.
 Token order verified: token (r, c) = 180-rotated image block (32 px). Token grid position from keys R2 0.99 (row) / 0.86 (col)
 (RoPE), from values only 0.81 / 0.78 (content). Plate position read as attention(detector) x value-decoded position: median
 error 16 cm (plate-weighted decoder 11-12 cm; L7/11/15 the same); with true token centres 5.9 cm.
## E120 toy fit of 1-6 programmed heads (+ sink, RoPE keys, shared values) on the same inputs: 10.6-11.4 cm median. The VLA's
frozen K/V do not support reading the plate position to better than ~11 cm in one layer => the tracker part of dest_swap_kb
(5 cm feature tracking against a stored reference frame) has no linear/one-head counterpart inside the network.
## E121 WHERE PROPRIO SHUTS THE DESCENT (lab/e121_descent_source.py; 29 failed kb hovers, lever on; B = believed eef moved to the
memorised place point; fraction of B-A in executed x10/y10/z10 when the STATE token's K/V read is patched from B):
 all odd (cross-attn) layers 0.85/0.94/0.93, all even 0.18/0.18/0.30; L3 0.54/0.55/0.67, L1 0.16/0.29/0.33, L2 0.17/0.18/0.29,
 every other layer <= 0.11. E121b per KV head: L1 group 3 (q heads 10, 11), L3 group 1 (q 3, 4, 5) 0.31/0.41/0.45, L3 group 3
 (q 10, 11) 0.14/0.19/0.24; all other groups 0. => a 3-KV-head PROPRIO CIRCUIT carries the pull and the descent decision;
 pull and descent move together in every head (no head separates them).
## E122 SUBTRACTING THE PROPRIO-XY DIRECTION MAKES IT WORSE (lab/e122_proprio_edit.py; P = Jacobian of the state token's K/V
w.r.t. eef x, y, consistency cos 0.83-0.84; W <- W (I - P P^T) on the circuit's k/v rows):
 hover z10 frozen +0.47 cm (P(descend) 0.24) -> circuit edit +2.3 (0.10), all groups +2.4, L3 only +1.4, keep half +1.4,
 reversed +3.0; virtual frame -4.4 (0.72). Damage on trained chunks 0.6-2.5 cm. => there is no 'hover direction' to subtract:
 the descent needs a POSITIVE proprio match with the memorised point (anchor, not a failure feature).
## E123 THE EXPERT KNOWS IT IS OVER THE PLATE (lab/e123_overplate.py): 'holding & within 4 cm of the (moved) plate' vs 'holding
& > 8 cm', leave-layout-out AUC L0 0.80, L1 0.90, L2 0.92, L4 0.91, L8 0.92 (swap layouts alone the same; proprio-only 0.62).
Within 6 cm: 0.93-0.94. E123b: the hand-to-plate error vector is NOT readable (R2 0.35/0.55, proprio-only 0.27/0.45).
## E124 COMPILED DESCENT RE-ROUTE (steerlib/wcircuit.py: APPENDED SwiGLU units; lab/e124_descent_circuit.py): two units added
to expert L4's MLP (2048 -> 2050; 4,320 numbers = 0.001% of the 450M weights; no original weight changed) = a clipped ramp:
gate = alpha x logistic probe 'holding over the plate' (E123, bias through a constant row, CV 5.6%), output = closed-form z knob
(prerelease L4) x DZ. Offline (29 hover frames, 21 far-transport frames, 33 trained chunks):
 alpha 1 DZ -0.08: hover endpoint z -2.5 -> -5.4 cm, executed z10 +0.5 -> +0.1; transport unchanged; trained free-hand change 0.85 cm.
 alpha 3 DZ -0.4: hover z10 -2.5, P(descend) 0.24 -> 0.55 (virtual frame 0.72); transport P(descend) 0.29 -> 0.33; trained
 chunks change 12.8 cm (it fires on trained holding chunks near the plate too: gate 15) - margin 2: hover 0.41, change 9.7 cm.
 Sim (with_circuit.py wrapper; harness note: ctx.patch of a submodule deletes it on restore -> Circuit.install patches _modules):
 fixeddose lever + circuit swap 2 eps 10-19 0/10 (the fixed-dose lever drifts 7-16 cm in x: the circuit never fires);
 dest_swap_kb + circuit 4/10 (kb alone ~4/10): remaining failures are 5-9 cm x misalignments at placing height, not hovers.
## RE-ANCHOR TEST (programs/candidates/reanchor.py, mechanism test with the tracker's delta): while holding, the state token's K/V
read at expert L1/L3 shifted by -J.delta (J by finite differences on the first frame): swap 2 eps 10-19 0/10 (gain 1: carry ends
~6 cm of the 15.6 cm toward the plate; gain 2: ~10 cm; both drift +6-10 cm in x), + open-loop lever 0/10 (y reached, x +8-14 cm).
=> the proprio anchor read by the 3-head circuit SATURATES (as E10's state shifts): it can be bent ~10 cm, not moved 15-20 cm,
and it does not fix the x drift that dest_swap_kb's feedback corrects. Target 2 status: the failure is an anchor with a ~10 cm
reach, located in 3 KV heads; neither subtraction (E122) nor a linear re-anchor (this test) moves it far; the image-based
over-plate descent route exists (E123/E124) but swap failures are xy misalignments first.
## E125 DEDICATED TASK PATH, offline (steerlib/taskpath.py, lab/e125_taskpath.py; 6 libero_90 tasks, demo 0 -> held-out demos 1-2):
 appended units at expert L3/L7/L11, 2k = 8 per layer (k = 4 up/write pairs as clipped-ramp unit pairs). GATE (closed form):
 logistic detector of 'this instruction in its scene' on the MLP input, positives = demo frames x instr (late flow steps,
 token mean), negatives = the same frames x the 12 bank instructions sharing most words (minimal pairs) + bank (demo 0 of all
 63 meta-train libero_90 tasks, 3 frames). Training-set gates: pos a >= 4.7, hard negatives max 0.2, bank max -1. WRITES: up rows
 and write vectors fitted on demo 0 through the fixed gates (flow loss, Adam 1e-3, 200 x 4). Size: 24 units, 51,840 numbers
 (17,280 fitted) = 0.012% of the weights; the 2048-unit MLPs are untouched.
 error frozen / demolora / assoc / TASK PATH: 9 .555/.474/.484/.488, 6 .708/.536/.540/.534, 71 .441/.388/.379/.395,
 0 .753/.472/.485/.504, 74 .451/.485/.520/.534, 18 .561/.373/.381/.460; mean .578/.455/.465/.486 (75% of the LoRA gain).
 Gates out of sample: own held-out demos 0.5-0.85; most scene-mates <= 0.03; minimal pairs 0.10-0.16 and they LEAK:
 6->7 (bottom/top drawer) .626 -> .770, 74->73 .458 -> .592, 74->75 .402 -> .517 (the writes are large; a 15% gate moves a lot).
## E125b + SPECIFICITY BY CONSTRUCTION (lab/e125b_taskpath_protect.py): detector negatives also old-task frames (trained spatial
 1-9, goal 1/4/6/8/9; NOT the 4 --damage tasks), and a PROTECT loss: flow loss towards the frozen chunk on the demo frames under the
 4 most similar instructions and on old-task frames (lam 1). Error: 9 .494, 6 .600, 71 .418, 0 .517, 74 .505, 18 .406; mean .490
 (72% of the LoRA gain; E125 .486). Leaks: 6->7 +.007 (was +.144), 74->73 +.014 (+.134), 74->75 +.028 (+.115), 9->10 +.011,
 71->72 -.002, others <= +.011. => the programmer fixes WHERE the change may act (gate + protect set), the demo fixes WHAT; the
 same mean gain with the minimal-pair leak removed. Entry: library/adapt_taskpath.py (tools/compile_taskpath.py,
 programs/templates/circuit_program.py).
## s7_demolorab = the FAIR one-demo LoRA baseline (--entry demolora_b: shuffled batch 4, lr 1e-3, cosine; --demos 1 --internal
--damage; held-out 20-29; damage = the adapted program on 4 trained tasks (goal 2, spatial 0, object 0, libero_10 2), eps 20-24,
frozen 19/20): 0 10/10 (dmg 0/20), 6 4/10 (16/20), 9 6/10 (0/20), 18 4/10 (0/20), 71 5/10 (1/20), 74 6/10 (16/20) => 35/60 on
the new tasks (frozen 1/60) but trained-task success 19 -> 0-1/20 on four of six tasks: the always-on one-demo adapter overwrites
the old skills. (Operations: a background `until ! pgrep -f <tag>` wait loop matches itself; the queued task-path run waited on it.)
## 13:55 OPERATOR NOTE: a routed LoRA (attached only when instruction/scene match) is one of our tools; GPT-6.2 Astra may be
consulted read-only for weight programming until 15:55 (ideas from it are marked [ASTRA]).
## E126 [ASTRA] DIFFERENTIAL ATTENTION-MASS READOUT of the plate position (idea and math from GPT-6.2 Astra, 14:05; implemented and
tested here: lab/e126_astra_mass.py). Two query heads per axis with logits s_i +- eps c_i against a reference token of value 1:
(h- - h+)/(2 eps) = p(1-p)(cbar - c_r) + O(eps^2), linear in the plate coordinate; c_i = key-decoded PLATE-CENTRE coordinates
(ridge on the RoPE'd keys, plate-weighted, sub-token target), s = plate score. Leave-layout-out (407 frames): cbar median 7.5-8.1 cm
(p75 10.3-10.8) at L1/L3/L5; exact 4-head emulation eps 0.02 7.6-7.9 cm (eps 0.1: 17.8, second-order terms). Better than E119/E120
(11-16 cm) - the gain comes from regressing the plate centre (not the token centre) from keys - but not the ~3 cm placing needs
(part of the floor is label noise: plate pixel = projected place point). Not built into the network.
## s7_taskpath (library/adapt_taskpath.py = E125b recipe; --demos 1 --internal --damage; held-out 20-29; 0 episodes):
 0 8/10 (dmg 19->19/20), 6 1/10 (18), 9 1/10 (13: libero_spatial 0 'pick up the black bowl ... place it on the plate' 0/5, the
 gate fires on the near-synonymous trained instruction), 18 0/10 (18), 71 0/10 (20), 74 5/10 (18) => 15/60 new-task (frozen 1/60),
 damage mean 17.7/20 (frozen 19). vs demolora_b 35/60 with damage 0, 16, 0, 0, 1, 16 /20.
 => the dedicated path protects old tasks by design (except a near-synonym) at 0.012% of the weights, but compiles less of the
 task than a LoRA in closed loop (offline 72% of the gain -> sim 14/34 of the gain over frozen). Gates measured offline at 0.5-0.85
 on the task's own unseen states: partial firing in closed loop is the likely loss (circuit_probe.py logs it; not yet run).
 Adaptation took 7-16 min (protect examples + 200 steps x 8 passes; slowed by my concurrent offline GPU jobs): too close to the limit.
## [ASTRA] Q2 (14:20, proprio anchor): hypothesis = the 3 heads recognise a LOCAL match; one Jacobian does not predict the finite
displacement F(s - delta) - F(s) over 15-25 cm, so gain >1 strengthens the pull while leaving the descent-triggering manifold.
Proposed edit: residual MLP after the heads' k/v_proj on the state slot fitted (ridge on fixed ReLU features) to the EXACT finite
shift; cheapest test = the exact patch from a paired (eef - delta) pass. Implemented as reanchor.py MODE=exact (closed-loop
oracle: state K/V from an extra pass with eef - delta every chunk while holding); sim test queued after the panels.
## [ASTRA] Q3 (15:00, task path vs LoRA in closed loop): likely causes = (1) partial gates (0.5-0.85) attenuate the correction on
the task's own unseen states, (2) k=4 x 3 layers may underfit critical moments (grasp, gripper), (3) offline error underweights
the executed prefix. First test proposed by Astra: keep the fitted (u, w) and replace the learned gate by the routed hard
episode gate -> library/adapt_routedpath.py (+ programs/templates/routed_path_program.py), reusing s7_taskpath circuits and
s7_routed keys (no new training); queued as s7_routedpath.
## s7_routed (library/adapt_routed.py: demolora_b adapter + steerlib/router.py episode switch from the VLA's own key = VLM L2
mean language-token and agentview-token outputs; threshold midway between own (0.9997) and the most similar library instruction
(0.93-0.95)): 0 10/10 (dmg 19/20), 6 5/10 (18), 9 7/10 (18), 18 2/10 (20), 71 3/10 (19), 74 6/10 (18) => 33/60 new-task with damage
 mean 18.7/20 (frozen 19), vs the same adapter always on (demolora_b) 35/60 with damage 0, 16, 0, 0, 1, 16. The router never
 fired on the 4 trained tasks (incl. libero_spatial 0 for task 9, where the gated task path did). Routing by the VLA's own
 instruction key keeps the one-demo LoRA's gain and removes its damage.
## 16:20 OPERATOR: the weight programmer must work WITHOUT demonstrations. library/adapt.py -> v9 (v8 kept as adapt_v8.py):
 - no demo: v4b teachers (retrieved trained skills whose execution contains the goal, skill sequences, counterfactual-layout
   frames, experience store) generate successes -> distilled LoRA relabelled with the new instruction (E96; MIN_DISTIL 1, E99) ->
   ROUTED by the VLA's own instruction x scene key (steerlib/router.py; key frame = first saved adaptation frame) -> the final
   program only attaches the adapter (internal-only); the text-level plan is never evaluated.
 - with demos: v8 unchanged, final adapter routed the same way.
 - Caveat for the panel: library/skills/experience.jsonl already holds session-5 records for some of these meta-train instructions
   (e.g. 'close the microwave', 'turn on the stove'): v4b retrieves them as arms (library memory, not a fresh zero-shot).
 Queued: s7_v9_nodemo and s7_selfimit_nodemo (--demos 0 --internal --damage) on goal_task 0 1 4 9, object_task 1 2, 10_task 8,
 libero_90 19 20 33; the frozen VLA is evaluated on the same held-out states in every row.
## s7_routedpath [ASTRA test] (task-path units of s7_taskpath, gate replaced by the routed hard episode gate; no training):
 0 10/10 (dmg 17/20), 6 2/10 (17), 9 2/10 (19), 18 1/10 (19); stopped before 71/74 to start the operator's no-demo panel.
 First 4 tasks: routedpath 15/40 vs taskpath (learned gate) 10/40 vs routed LoRA 24/40. => the partial gate costs a little;
 the main loss is CAPACITY (k=4 units x 3 layers, 17k fitted numbers) vs the rank-8 LoRA. Routing (not gating) is the right
 protection; capacity is the lever for the programmed path.
 Note: from 16:27 an unrelated GPU training job (not ours, left untouched) shares the GPU; adaptations take ~21 min instead of 13.

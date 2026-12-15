# SESSION 3 (2026-10-30, from 20:08). GPU healthy again (86 TFLOPS). One simulator job at a time.
## 20:08-20:40 panel v056 (end of session 2): 40/80 (frozen 5/80, v033 35/80). Gains: goal_lan 8 0->3 (canon_v16),
spatial_lan 0 0->3 (v15), spatial_lan 4 2->3; losses within noise (goal_lan 6 4->3, spatial_lan 7 5->4). notes/panel.md.
## E42 (lab/e42_action_knobs.py): THE WHOLE ACTION IS A SET OF 8 INDEPENDENT CLOSED-FORM KNOBS AT EXPERT L0
Method: DIS (control view, extends E40). Jacobian of 8 chunk features (endpoint x/y/z over 50 steps; rotation rx/ry/rz summed
over the first 10 steps; mean gripper action of the first 10 steps; speed = |mean translation| of the first 10 steps) w.r.t. an
additive vector at expert L0/L4/L8 (all action tokens); phases reach / transport / pre-release (last 2 holding chunks) of trained
spatial successes (rec10 + none recordings), train tasks 0-4,6,8, TEST tasks 5,7,9. Cost: ~10 s per (phase, layer).
- consistency cos(obs, mean): x/y/z 0.89-0.94, grip 0.90-0.96, rz 0.80-0.85, rx/ry 0.65-0.76, speed 0.47-0.65.
- the 8 row-normalised mean Jacobian rows have singular values 1.34 ... 0.46-0.77: FULL RANK 8, nearly orthogonal.
- knobs P = pinv(J_mean) (720 x 8): moving one feature by a step (8 cm, 5 cm z, 0.3 rad, 1.0 grip, 0.3 speed) on UNSEEN tasks:
  diagonal gain 0.86-1.10 for every feature at L0 in every phase (e.g. transport L0: x .94 y .94 z 1.00 rx .89 ry .95 rz .96
  grip .95 speed .98), cross-talk mostly < 0.1 (speed knob leaks 0.1-0.3 into x/y and vice versa: speed is not independent of the
  endpoint, as expected). L4/L8 similar, gripper knob overshoots (1.2-1.8) there.
- E42b: knobs computed on SPATIAL scenes applied to libero_goal observations (other scenes, objects, tasks): diag 0.85-1.15
  (grip 0.93-1.15), max off-diagonal 0.3 (speed). The interface is scene- and task-independent.
=> A small set of closed-form knobs covering the whole action exists at the first expert layer; one backward pass per observation,
no training. Saved directions/knobs_{reach,transport,prerelease}_L{0,4,8}.pt ({"P": 720x8, "Jm": 8x720, "features"}).
## E43 (lab/e43_release_counterfactuals.py): WHAT DECIDES THE RELEASE (23 pre-release obs = last holding chunk of trained successes)
release_at = first step with gripper < 0 in the predicted chunk (base median 8, P(<10 steps) 0.57, P(any) 1.00).
  state x/y shifted 2/4/8 cm, z +3/+6 cm: median 6-11, P(any) 1.00 (no effect)
  wrist or agentview image translated 8/16/32 px: median 7-10 (no effect)
  wrist image from a transport chunk: 15; agentview from transport: 21; BOTH images from transport: 30 (P(<10) 0.00)
  eef position from transport: 18; whole state from transport: 21
=> the release is NOT a fine alignment test (robust to 8 cm state shifts and 32 px image shifts); it is a phase judgement from the
global context (both images, and a state far, ~15-20 cm, from the memorised place point). This fits the swap failure: the
hand hovers over a moved plate in a scene whose global context is not 'arrived' (E27: phase in both images).
## E44 (lab/e44_release_levers.py): the closed-form GRIPPER KNOB is a selective release lever; the single neuron is not
On holding obs where the VLA does not release (transport chunks; pre-release obs with transport images, base release_at 30-42):
  knob grip L0 dose -1.0: release at step 0 in 100% of obs, endpoint side effect 0.4-0.8 cm (dose -0.5: no release: threshold)
  knob grip L4 dose -1.0: 100%, 0.8-1.2 cm
  neuron expert L4 #1855 (E28) dose -2: 100% but endpoint moves 22-25 cm (dose -1: 17-26%, 8-12 cm)
=> the closed-form knob is ~30x more selective than the best single neuron: the single 'gripper neuron' is entangled with the
motion; the pinv direction holds the 7 other features fixed by construction. Method: DIS (E42) + comparison.
## 21:00 dest_swap_kb.py = dest_swap_fb2 with the 8-knob interface (x, y commanded; z, rotation, grip, speed held at 0 change) and
the release = gripper knob (REL_DOSE -1.5) gated on settling within 3 cm of the tracked goal for 2 chunks.
spatial_swap 2 eps 0-4: 4/5 (dest_swap_fb v1-v3 3/5 on the same eps; eps 0 and 4 failed with fb in every run, succeed now).
The release knob did NOT fire in any episode: the VLA released by itself in all 4 successes; ep 2 failed by an early self-release
4.7 cm off in x (tracked shift -20 cm vs -15.6 in the other eps: a tracking error). Hypothesis 'the old 2-column interface pushed
the gripper closed' REJECTED offline (its predicted grip change is -0.02). Difference fb -> kb not yet attributable (n=5);
screening kb on spatial_swap 0, 4, 5, 7, 9 (eps 0-4).
## 21:00-21:20 dest_swap_kb screening (eps 0-4): spatial_swap 4 2/5, 0 2/5, 5 1/5, 7 0/5, 9 0/5 (+ 2: 4/5). Failure anatomy
(traces): the VLA carries the bowl to ~3-7 cm of the tracked goal and hovers ~10 cm HIGH (z 1.06-1.10 vs place 0.96); fb2's
feedback gate (hand low) therefore never engaged; tasks 7/9 (x shifts -26 cm): hand stops at x -0.06..-0.12 and overshoots y;
swap 4: two early drops mid-air. The knob release fired in 6 episodes, one success 3 steps after it (swap 0 ep 3).
kb2 (3-D integral feedback when the hand stalls, z once within 4 cm): 0 0/5, 5 2/5, 9 1/5, 2 4/5 = 7/20, same as kb (7/20).
## VERIFIED 20:50 -> INDEX v059: dest_swap_kb spatial_swap 2 held-out 18/30 vs frozen 0/30 (PROMOTED). dest_swap_fb (2-column
pinv interface, same program otherwise) was 9/30: the 8-knob interface (holding z, rotations, gripper and speed fixed while x, y
move) doubled held-out success of the purely internal controller. (Not from the release knob: it never fired in dev successes.)
## E45 (lab/e45_knob_adapter_additivity.py): STEERING x ADAPTER ADDITIVITY (transport obs, test tasks 5,7,9)
With a stored LoRA adapter attached, the frozen-model knobs keep their gain and the effects add up:
  adapter                        knob diag (8 features)            additivity error per knob
  sp1_one_expert (expert q,v)    0.94 0.96 1.02 0.98 0.99 0.98 0.99 0.99   0.02-0.10
  sp1_one_vlm (VLM q,v)          0.92-1.00                                  0.01-0.09
  swap4_all_both (VLM+expert)    0.88 0.90 0.87 0.76 0.82 0.92 1.00 0.73    0.03-0.19 (speed)
  selftrain spatial_lan 0 (VLM)  0.89-1.00                                  0.00-0.03
=> adapters and the closed-form knobs compose linearly (additivity error mostly < 10%); the knob interface computed once on the
frozen model can be stacked on any adapter (largest gain loss 0.73-0.88 for the strongest two-site adapter).
## E46 dest_swap_mpc (model-predictive: per chunk predict the VLA's own 50-step endpoint, dose knobs so it ends at the goal):
spatial_swap 0 eps 0-1: 0/2, steady error (-6, -5) cm: the VLA's predicted 50-step endpoint already points 9 cm toward the goal
but the hand does not move -> the 50-step endpoint is not what is executed under 10-step re-planning. + COMMIT (execute 50 steps
once within 10 cm and the VLA plans a release): 0/10 (swap 0 and 2): commits fired at the start of the transport, releases 5-7
cm off. Discarded.
## E47 (lab/e47_procrastination.py): RECEDING-HORIZON PROCRASTINATION - the internal cause of the hover
On every near-goal holding chunk of the saved kb episodes (137 chunks), the VLA's predicted chunk with the episode's lever:
release planned at step 32-34 (median) in successes AND failures, P(release within the 10 executed steps) 0.00 / 0.11; planned
xy motion 1.7 cm in the executed 10 steps vs 13 cm over 50. Per episode the planned release_at stays FLAT across re-plans
(e.g. 34, 34, 31, 38, 32, 36, 34). Control (trained spatial successes, rec10, same analysis): the planned release COUNTS DOWN by
-10.2 steps per 10-step re-plan (e.g. 43, 32, 22, 13; 36, 25, 15, 5, 0): in-distribution the VLA keeps a coherent clock to the
release; under the steered swap the clock freezes and the release stays ~30 steps ahead forever. Together with E43 (the release
is a global-context phase judgement, robust to 8 cm state / 32 px image shifts), this is the mechanism of the release bottleneck.
## E48 (lab/e48_clock_knob.py): no linear clock. Feature 'clock' = sum_s sigmoid(4 g_s) (steps before the release); its Jacobian
at expert L0 is consistent (cos 0.94) but the response is BISTABLE: dose -2 nothing, -4 -> release at step 0 for every obs,
+4 -> no release; it never shifts the release by a graded number of steps, and advancing it does not bring the planned motion
forward. The gripper timing at L0 is a switch (consistent with the threshold of neuron #1855, E28), not a clock.
## E49 (lab/e49_early_knobs.py): knobs on the EXECUTED motion. Features: displacement over the first 10 steps (x10, y10, z10),
rotation (first 10), grip. pinv at expert L0 (transport + prerelease obs): consistency cos 0.70-0.91 (lower than the endpoint
rows), but gain 0.87-0.89 on unseen tasks for 1-5 cm commands (off-axis 0.05-0.3 cm), 1.17-1.20 on swap hover chunks; reach
version gain 0.93-0.94. Saved directions/early_{transport,reach}_L0.pt (P 720 x 7).
## dest_swap_v (endpoint knobs for the transport, executed-motion deadbeat knobs for the final approach, gripper-knob release):
spatial_swap 9 2/5 (kb 0/5), spatial_swap 0 0/5: the hand reached within 1.5 cm of the TRACKED goal and the release fired, but
the wrist frames show the bowl landing on the plate rim and sliding off: tracking + rim-grasp offset ~4-5 cm. dest_swap_vh (v +
virtual-frame hand-back + internal nudge-and-retry): 0 0/5 (slow final approach, time out after hand-back/nudge cycles), 9 2/5.
On these two tasks the program-carry hybrid carry_handback4 stays better (held-out 8/30, 17/30). Controller tuning stopped here.
## 21:10 dest_swap_kb spatial_swap 2 eps 5-19 (saved obs): 6/15 -> dev 10/20 (held-out 18/30).
## E50 SELF-DISTILLATION OF THE INTERNAL CONTROLLER INTO AN ADAPTER (steering x adapter)
Data: the 6 kb successes among eps 0-9 of spatial_swap 2 (92 chunks; the VLA's OWN actions, steered internally by the knob lever).
Adapter: rank-8 LoRA on the action expert's q/v (tools/train_adapter.py, KEEP_LABEL=1: original instruction), 300 steps, ~25 s.
Offline (lab/e50_distil_offline.py, holding chunks of UNSEEN kb episodes 10-19, lever off): the adapter alone reproduces 0.65 of
the lever's place-point shift (IQR 0.55-0.70); on other tasks with the same plate move (spatial_swap 4 / 5) 0.31-0.41;
adapter + full lever 1.5 / 1.2-1.3 of the lever shift (additive, E45 -> overshoot). 600 steps: slightly less (0.56). VLM+expert
adapter: 0.62.
SIM, spatial_swap 2, unseen eps 10-19 (frozen 0/10):
  adapter alone (programs/candidates/adapter.py, STEER_ADAPTER=kbdistil_swap2_expert, 10-step chunks)   9/10
  teacher dest_swap_kb (same eps)                                                                        4/10
  kb + adapter, lever dose scaled 0.35 (dest_swap_kba.py)                                                5/10
=> the student beats its teacher: 6 self-generated successes of a purely internal controller, distilled in 25 s, make the VLA
alone solve the swapped layout 9/10. Contrast session 1: an adapter distilled from 7 PROGRAM-CARRY hybrid successes gave 1/10:
what makes the distillation work is that every training action is the VLA's own (only its internal destination was steered),
so the adapter only has to learn a destination shift, not a foreign motion style. Combining adapter + scaled lever did not add
(5/10): the lever (tracking errors, feedback) now only perturbs a policy that already knows where to go.
VERIFY requested 21:35 (programs/candidates/kbdistil_swap2.py, held-out 20-49). Running: per-task adapters from 1-2 kb
successes (spatial_swap 4, 0, 5) and cross-task transfer of the swap-2 adapter (swap 4, 5).
## E52 (lab/e52_adapter_what.py): what the distilled adapter learned. Endpoint shift caused by the adapter on holding chunks:
swap obs -4.4/-10.4 cm (x/y); TRAINED-layout obs (plate at its trained spot) -2.1/-9.1; swap state + trained images -3.3/-9.3;
trained state + swap images -3.7/-10.4; swap obs with another instruction (spatial 5) -1.1/-5.1. => a memorised destination
shift tied to the instruction, barely modulated by the images (11.4 vs 9.5 cm): the adapter re-memorises the place point for
this task (like the policy's original training), it does not learn to read the plate from the image.
## 22:05 VERIFIED: kbdistil_swap2 (adapter alone, self-distilled from 6 kb successes) spatial_swap 2 held-out 28/30 vs frozen
0/30 (PROMOTED, v062). Best swap result of the project (carry_handback2 20/30, teacher dest_swap_kb 18/30, dest_swap_fb 9/30).
## E51 sample efficiency / iterated self-distillation (sim, unseen eps 10-19, frozen 0/10 everywhere)
round 1 (teacher kb successes only):   swap 4: 2 eps -> 3/10   swap 0: 2 eps -> 1/10   swap 5: 1 ep -> 1/10   swap 2: 6 eps -> 9/10
cross-task: swap-2 adapter on swap 4 0/10, on swap 5 2/10.
round 2 (5 successes each = teacher kb eps 0-9 + round-1 student successes on eps 0-9; student dev rates 2/10, 2/10, 2/10):
   swap 4 0/10 (round 1: 3/10), swap 0 1/10, swap 5 4/10.
Round-2 swap 4 failures: grasp fine, carries to y ~0.10 (goal ~0.08), hovers at z 0.97-0.99, no release (E47 pattern).
=> 6 successes of the right task are enough on swap 2; on 4/0/5 the teacher itself is weak (20-40%) and pooling 5 successes did
not reliably improve: noisy (10 eps per arm) and the students inherit the hover.
## adapter_ra.py: ADAPTER (where) x RELEASE ASSIST (when), gated on the VLA's OWN plan. Each chunk after the transport, one
extra forward pass gives the VLA's planned release_at; if it does not count down (>= previous - 5, incl. 'none planned') while
the hand stalls (< 1.5 cm per chunk) for 2 chunks, the closed-form gripper knob fires. No tracking or reference.
v1 (STRICT: a release must be planned): swap 4 2/10 (adapter alone 0/10); fired in 2 eps, both succeeded 2 steps later.
v2 (relaxed, 'none planned' counts as frozen), eps 10-19: swap 4 2/10 (fired 7, 2 successes right after), swap 5 3/10 (alone
4/10; fired 3, all failures), swap 0 1/10 (= alone), swap 2 9/10 (= alone; fired once, in the failure).
=> the assist turns some hovers into placements (all its successes are causally attributable: success 2 steps after firing), but
when the adapter's place point is off by > 3 cm, a release there fails: precision of WHERE, not WHEN, is now the limit.
## 22:20 GRASP RETARGETING, swap_pp.py (reach knobs knobs_reach_L0 dosed by the tracked pick offset until the grasp; then the kb
place controller): goal_swap 9, 1, 8, 2, 4 eps 0-4: 0/25. The internal reach shift works: the VLA grasps at the moved pick
location in most episodes (tracked pick offsets match the known moves: goal_swap 1 (-13.2, -5.5) vs true (-11, -5); 8 (3.6,
9.6) vs (4, 13); 9 (12.9, 3.0) vs (11, 5); grasps logged in 21/25 eps). Failures: place tracking (goal_swap 8 true (-25, -3) ->
tracked (18, -15), (-14, 18), (-47, -43); 9: 22-34 cm, inconsistent across eps) and objects dropped 20-40 steps after the
grasp. goal_swap stays a perception problem (destination tracking); the internal pick half of the full controller works.
## 22:45 multi-task self-distilled adapter (kbdistil_multi4: 21 pooled successes of swap 2/4/5/0, 600 steps), eps 10-19:
swap 2 5/10 (per-task 9/10), 4 3/10 (per-task 3/10 r1, 0/10 r2), 5 6/10 (per-task 4/10 r2), 0 0/10 (1/10): 14/40 vs per-task
14-17/40. Sharing helps the task with the fewest own successes (5) and costs the best one (2): no free lunch from pooling.
## GATING ABLATION (paper target 2): dest_swap_kb with GATE=always (lever on from the first chunk) on swap 2 eps 10-19: 0/10 vs
4/10 gated on holding (same episodes, same lever). The always-on destination lever also moves the REACH (shared planar code,
E41): the grasp misses. WHEN the internal lever acts is decisive. (Session 2: open loop 0/2 vs feedback 3/5; v3 lever switched
off during the descent 0/1 vs latched 1/1.)
## swap 7 self-distillation with another internal teacher: dest_swap_v (executed-motion knobs; all actions the VLA's own) eps 0-9:
3/10 (swap 9: 0/10, earlier 2/5); adapter from the 3 successes (vdistil_swap7_expert): unseen eps 10-19 2/10 (frozen 0/10).
Sample-efficiency curve of self-distillation (swap tasks, unseen eps): 1 success 1/10, 2 -> 1-3/10, 3 -> 2/10, 5 -> 0-4/10,
6 -> 9/10 (swap 2), pooled 21 (4 tasks) -> 0-6/10 per task.
## E53 (lab/e53_bank_keys.py): retrieval keys for an AdapterBank (which stored adapter fits this scene? trained vs swap layout of
the same task share the instruction). First-chunk VLM activations, nearest class mean, 10 classes (trained/swap x 5 tasks):
mean-pooled image tokens 0.82-0.84 (14-16 same-task layout confusions /90); language 0.76-0.87; un-pooled agentview tokens
(64 x 960) L2 0.97 (3 confusions), L8 0.93, L14 0.96. The layout lives in which token sees what, not in the pooled vector.
## 23:00-23:25 goal_lan 3 by COMPOSITION with the knobs (programs/candidates/open_knob_place.py): sub-skill 1 'open the top drawer
of the cabinet' (VLA; handle and pull located from the robot's own motion, as open_then_place), return to the start pose
(position + orientation), sub-skill 2 = the VLA's OWN trained carry 'put the bowl on top of the cabinet' whose memorised place
point (reference libero_goal__4) is moved by the E42 knobs (x, y, z) into the self-located drawer (handle + FRAC x pull,
handle z + DZ), feedback when slow, gripper knob after settling. eps 0-4: 0/5 (FRAC 0.5), grid FRAC 0.3/0.2 x DZ 0.06/0.09: 0/20.
What works: the drawer opens 4/5 (pull 16-18 cm), the VLA grasps the bowl after the pose reset and its OWN carry keeps the rim
grasp (session 2's program carries dropped it) and is retargeted by the knobs: ep 1 hand 0.6 cm (xy) from the drawer target,
release by the VLA itself. What fails: the bowl lands in front of / on the front wall of the drawer and ends tilted (frames):
the rim grasp holds the bowl several cm off the hand, so a hand-centred target misses a drawer interior ~10 cm deep.
Parked: needs the bowl's offset relative to the hand (e.g. from the wrist image) - a placement-precision problem, not steering.
## 22:50 E54 / CORRECTION OF THE 'RELEASE BOTTLENECK'
E54 (lab/e54_student_release.py): on the TEACHER's near-goal chunks (swap 2 eps 10-19) the distilled adapter plans NO release in
85% (frozen+lever: release planned at ~26, 17% within 10 steps): it does not want to put the bowl down where the teacher hovers
(3-7 cm off its own learned place point). E54b: in the STUDENT's own successful rollouts (eps 10-14, 5/5) the predicted chunk
plans no release either (release_at 50 at almost every re-plan). Then how do they succeed? Gripper state at the success step:
student 0.0015-0.0023, teacher kb 0.0019-0.0022, frozen VLA on TRAINED spatial 2 0.004-0.007 = STILL CLOSED in every success.
=> LIBERO's success check fires as soon as the HELD bowl rests on the plate; the episode ends before any release. The bottleneck
of the swap programs is the DESCENT onto the target, not the release: failing episodes hover 4-10 cm high (kb: z 1.06-1.10 vs
place 0.96; round-2 swap-4 adapter: 0.97-0.99 vs 0.93) and never lower the bowl. Re-read of earlier numbers: E47 successes plan
-8.5 cm of descent over 50 steps vs -1.7 cm in failures; the release-assist successes (adapter_ra) came from DROPPING the bowl from
~4 cm above the plate. E43/E44/E47/E48 remain correct as statements about the VLA's gripper plan (and the gripper knob is still a
selective release lever, e.g. for tasks whose predicate needs a release), but the hover's cause for success is the missing
descent (the 'frozen countdown' of the release is a symptom of the same 'not arrived' state). Next: a DESCEND assist (z knob).
## 23:35 VERIFIED: kbdistil_all_swap4_descend (adapter from 6 self-generated successes + descend assist) spatial_swap 4 held-out
10/30 vs frozen 0/30 (PROMOTED, v069; program-carry hybrid carry_handback2 11/30).
## kb3 = kb + descend assist (z knob when stalled after the transport), eps 0-4: swap 4 3/5 (kb 2/5), 0 0/5 (2/5), 5 1/5 (1/5),
7 0/5, 9 0/5. Descending only helps where x/y is right (swap 4); on 0/7/9 the tracked x/y is off by 3-7 cm (bowl on the rim).
## E55 (lab/e55_knob_sparsity.py): the knobs are DENSE. Greedy OMP of each knob column with expert-L0 down-projection columns
(2048 neurons): 1 neuron 1-5% of the knob's gain, 4: 6-12%, 16: 17-29%, 64: 45-59%, 256: 84-94% (cos 0.96-0.98). The motion code
lives in directions spread over ~10% of the neurons, not in single neurons (cf. E44: the 'gripper neuron' is entangled).
## dest_explore.py (no perception: fixed internal destination offsets on a 5x5 grid of +-24 cm while holding + descend): spatial_swap
1 eps 0-19: 0/20. Frames: in spatial_swap 1 the bowl to pick and the plate EXCHANGED places (the pick moved too), so place-only
exploration cannot work there; a pick + place search (4-D) is too costly per episode. Parked.
## 00:20 LIBRARY REUSE BY RETRIEVAL (programs/candidates/swap_bank.py; keys lab/e56_bank_keys_build.py -> adapters/bank_keys.pt)
AdapterBank (steer.lora) holding the 3 self-distilled swap adapters (spatial_swap 2, 4, 5) behind one set of LoRA slots. At the
first chunk the program reads the VLA's own VLM-L2 agentview-token activations (un-pooled, E53) and retrieves the nearest of 6
class keys (trained 2/4/5 -> adapter OFF, swap 2/4/5 -> its adapter + descend assist); it never reads suite or task id. Keys from
dev eps 0-9; test eps 10-14 (first try had a bug: a capture hook that returned the stored tensor replaced the layer output).
Retrieval: 30/30 correct (margins 0.009-0.10). Success: spatial_swap 2 5/5, 4 3/5, 5 3/5 (frozen 0/5 each); TRAINED spatial 2
5/5, 4 3/5, 5 3/5 (adapter off = frozen VLA; frozen baseline 0.8 / 0.6 / 0.9 on 10 eps). => the same instruction gets the
memorised-layout adapter only when the network's own image activations say the layout is the swapped one: safe conditional
reuse decided from an internal signal (paper target 2: WHERE = which adapter; target 3: reuse).
## 00:30 VERIFIED: kbdistil_all_swap5 (adapter alone, 10 self-generated successes) spatial_swap 5 held-out 13/30 vs frozen 0/30
(PROMOTED, v070; carry_handback2 8/30). Registered in adapters/registry.json -> auto.py uses it for spatial_swap 5.
## E57 (lab/e57_foreign_actions.py): why self-distillation works on internal-controller data and not on program-carry hybrids.
Frozen-VLA flow-matching loss (4 seeds) on the training chunks: trained spatial 4 (frozen successes) reach 0.12 / carry 0.08;
swap 4 kb successes (internal knob controller) reach 0.16 / carry 0.58; swap 4 carry_handback2 successes (session 1 hybrid
adapter data) reach 0.52 / carry 1.07. The internal controller's carries are 'off-policy' only in WHERE they go (loss 0.58), the
hybrid's are foreign motions (1.07, and its saved hand-back phases add foreign states): a rank-8 adapter learns the first (28/30
held-out on swap 2) but not the second (1/10, session 1).
## 00:25 panel v071 running (auto.py: spatial_swap 2 -> adapter via registry; the other swap tasks unchanged).
## E58 (lab/e58_destination_entry.py): the natural destination does NOT travel through the expert MLP outputs. Same holding obs (goal
scene), instruction A vs B with different destinations (stove / plate / top of the cabinet; 54 pairs with > 3 cm endpoint change):
patching ONLY the expert L0 (L4, L8) MLP output of run B into run A reproduces -0.11 (-0.04, -0.00) of the destination change;
its knob-subspace part the same, the rest 0. => the memorised destination is re-read from the prefix through cross-attention
(E23: destination words read at expert L7/L11), not carried in the MLP stream; the E42 knobs are a CONTROL INPUT that overrides
the plan from the residual stream (linear, shared), not the natural pathway. Consistent with E52 (the adapter, acting on q/v
projections, i.e. on what attention reads, re-memorises the destination) and E37 (VLM-layer vectors cannot move it).
## E59 (lab/e59_merge_adapters.py): COMPOSITE of two self-distilled adapters by weight-delta merging (library/composites/
swap2_swap5_merged.pt = sum of scale*B*A of kbdistil_swap2 and kbdistil_all_swap5). Offline, holding chunks of unseen kb eps 10-19,
fraction of the task's lever shift reproduced: swap 2: own 0.67, the swap-5 adapter 0.38, merged sum 0.92, average 0.53;
swap 5: own 0.48, swap-2 adapter 0.46, merged sum 0.90, average 0.50. The two adapters learned largely the SAME correction (the
plate moves to the same spot in both layouts: tracked -15.6 / -15.5 cm y) and their deltas add: the merged composite is closer to
the full shift than either alone. (Offline in-place bf16 add/subtract is not bit-exact: use ctx.edit_weights in programs.)
## E60 (lab/e60_descent_counterfactuals.py): WHAT GATES THE DESCENT (the real placing bottleneck). Near-goal holding chunks of kb
episodes with the lever on; planned descent in the executed 10 steps (z10) / 50 steps:
                                      kb FAILURES (n=43)     kb SUCCESSES (n=26)
  as is (lever)                        -0.1 / -2.4 cm         -2.2 / -9.4
  virtual-frame state (eef - delta)    -4.0 / +0.8            -7.1 / -4.3
  trained-layout pre-place images      -3.5 / +5.6            -5.7 / +1.6
  both                                 -1.5 / +8.9            -3.5 / +5.7
  virtual-frame state, lever off       -3.7 / +0.2            -6.2 / -4.5
(+ over 50 steps = down then back up: a complete place-and-lift plan.) => in the hovers the VLA does not descend because neither its
proprio state nor its images say 'at the memorised place point'; either one alone restores an immediate descent. This is why the
virtual-frame hand-back hybrids work (carry_handback), why the internal destination lever alone hovers (the hand moves, the state
stays 'elsewhere'), and why the z-knob descend assist (or re-memorising the place point by self-distillation) fixes it.
## 23:32 PANEL v071 (auto.py with the adapter registry: spatial_swap 2 -> self-distilled adapter): 40/80 = v056 (40/80; frozen 5/80,
v033 35/80). Differences are within noise (goal_lan 8 3->4, goal_lan 7 5->4, spatial_swap 0 3->2). The session's gains are not
visible on the fixed panel: they are on tasks outside it (spatial_swap 4: 10/30, 5: 13/30 held-out) or on held-out states of a
panel task that is already 5/5 on eps 0-4 (spatial_swap 2: 20/30 -> 28/30 held-out).
## 23:55 composite + ablations (sim, eps 10-19, frozen 0/10)
- MERGED composite (E59 sum of the swap-2 and swap-5 adapter deltas, composite_apply.py): spatial_swap 2 1/10 (the swap-2 adapter
  alone 9/10), spatial_swap 4 1/10. Traces: grasps fine, then carries 7-10 cm PAST the plate in -y (y 0.00..-0.07 vs ~0.07) and
  hovers: both adapters encode the same correction, the sum doubles it. The offline 'fraction of the lever shift' (0.92) was
  measured on the teacher's mid-transport states and missed the closed-loop overshoot. Lesson: merge adapters that encode the
  SAME correction by averaging, different corrections by summing; validate merges in closed loop.
- FIXED vs ADAPTIVE dose (paper target 2): dest_swap_kb with FB=0 (lever dose = tracked offset, no feedback) spatial_swap 2
  0/10 vs FB=0.5 4/10 (same eps). With WHEN (always-on 0/10) this gives two clean ablations on the same 10 episodes.
- Descend assist WITHOUT the stall gate (fires 1 chunk after the hand moved 10 cm): swap 4 4/10 = gated 4/10: for the descent the
  stall gate does not matter (n=10).
## 00:15 kb4 (kb transport + virtual-frame hand-back when stalled, lever off): swap 0 1/5, 9 0/5, 7 0/5, 2 3/5: no gain; on 7/9 the
internal transport does not get close enough (x shifts ~26 cm). kb3 on spatial_swap 3/6/8: 0/15 (tracking). goal_swap 1/9 first
frames: several large objects move (cabinet, rack/stove, bottle/bowl): perception problem, parked.
## E61 (lab/e61_descent_radius.py): CAPTURE RADIUS of the descent gate. Failed-hover chunks with the believed eef moved toward the
memorised place point by alpha x delta: planned descent in the executed 10 steps vs believed distance to the memorised place point:
0-2 cm -4.0 cm (P(descend) 0.67), 2-4 -5.5 (0.84), 4-6 -6.6 (0.84), 6-9 -5.6 (0.75), 9-13 -2.9 (0.64), 13-20 -0.8 (0.32), 20-40
+3.6 (0.00). => the VLA descends to place when its proprio state is within ~10 cm of its memorised place point; the swap shifts
(15-26 cm) put the real hand outside this radius, so an internal destination lever that moves only the hand hovers, while a
virtual frame, a z knob, or an adapter that re-memorises the place point (E52) gets it down.
## E62 (lab/e62_adapter_layers.py): where the self-distilled adapter writes the destination (kbdistil_swap2, LoRA q/v on all 16
expert layers; holding chunks of unseen eps 10-19; full adapter shift (-2.3, -10.1) cm). Adapter kept in ONE layer: 0.02-0.12 of
the shift (max L14 0.12, L0 0.10, L11 0.09); ONE layer removed: 0.83-1.01 (largest costs L11 0.83, L14 0.84, L13 0.88, L0 0.89);
odd (cross-attention) layers only 0.43, even (self-attention) only 0.49 (additive); q only 0.28, v only 0.66.
=> the learned correction is distributed over the whole expert and mostly in the VALUE projections (what is read, not where
attention goes), with the destination-reading cross-attention layer L11 (E23) among the largest contributors. Contrast E42: the
knob interface concentrates the same kind of change in one additive vector at L0.
## 00:30 SAMPLE-EFFICIENCY CURVE of self-distillation, spatial_swap 2 (adapters from subsets of the 6 kb successes of eps 0-9,
300 steps each; unseen eps 10-19; frozen 0/10): k=1: 5/10 (ep 0, 16 chunks), 8/10 (ep 3, 17 chunks); k=2: 9/10 (eps 0,1),
9/10 (eps 4,5); k=3: 6/10 (eps 0,1,3); k=6: 9/10. => ONE self-generated success of the internal controller already teaches the
frozen VLA the new layout at 50-80%, two at 90% (task-dependent: on swap 4/0/5 1-2 successes gave 1-3/10, E51). This is the
'one-shot fine-tuning' comparison point the mission asks for, reached from the VLA's own steered behaviour (no demonstration).
## 00:50 COMPOSITION ON AN UNSEEN TASK COMBINATION (paper target 3; programs/candidates/compose_lan_swap.py). The swapped layout of
spatial_swap T given the PARAPHRASED instruction of spatial_lan T (paraphrase x layout: never used in development; success depends
only on the layout). Dev eps 10-19, frozen with the original instruction 0/10:
  task 5 ('grab black bowl on ramekin and set it on plate'): paraphrase only 0/10, paraphrase + layout adapter 0/10,
         canon_v16 rewrite + layout adapter 7/10 (rewrite = 'pick up the black bowl on the ramekin and place it on the plate')
  task 2 ('lift the black bowl from the table center and put it on the plate'): 0/10, 2/10, canon + adapter 1/10 (rewrite 'pick up
         the black bowl ON the table center ...' != trained 'from table center': the language entry is the weak link, as on
         spatial_lan 2 alone, 10/30 held-out)
=> two library entries learned on different perturbation types (language: general rewrite rule; layout: self-distilled adapter)
compose on a combination neither saw, and neither works alone (E52: the adapter's shift is tied to the trained wording).
VERIFY requested (spatial_swap 5, MODE canon_adapter; the adapter never saw eps 20-49).
## 00:20-00:45 spatial_swap 3/6/8 frames: the plate trades places with ANOTHER bowl (6, 8) or the cabinet and plate move (3);
spatial_swap 1 = pick bowl <-> plate exchange. Exchange hypothesis (offsets from the reference pick/place points only, no tracking):
- swap_pp.py HYP=exchange (reach knobs, then endpoint place lever): 0/5; the VLA grasps the exchanged bowl, but the ~28 cm place
  shift is beyond the endpoint lever's closed-loop range (hand stops ~15 cm short, as on swap 7/9).
- swap_vel.py (reach knobs, then executed-motion 'velocity' knobs deadbeat on the VLA's own 10-step motion for the whole transport):
  v1 0/5: after the off-memory grasp the VLA does NOT lift, it drags the bowl along the table (lift gate never opened); in 2/5 the
  hand still reached 2-4 cm of the goal. v2 (engage on holding, carry height +8 cm via the z10 knob): 0/5, the bowl is dropped in
  4/5 during the internally driven carry; ep 1 ends 3.7 cm from the goal, holding, no contact success. Parked.
Lesson: the internal levers steer the VLA's motion well within ~15-20 cm of its memorised behaviour; beyond that (28 cm, off-memory
grasps) its grasp-keeping and lifting break down - the same regime where the program-carry hybrids also fail (swap 1: 0/5).
## 00:55 language self-distillation, spatial_lan 2 (weakest language task, canon 10/30 held-out): expert q/v adapter from 3 canon_v7
successes (eps 1, 4, 8; 6 chunks of 50 steps), labelled with the RAW paraphrase; test = raw paraphrase + adapter, no rewrite:
unseen eps 10-19 3/10 (= the canon_v7 teacher 3/10 on the same eps; canon_v16 eps 0-9 3/10; frozen 0/10). The student equals
the teacher here (3 successes); on swap 2 it surpassed it (E50). (In-sample eps 0-9: 4/10, not counted.)
## 00:28 VERIFIED: compose_lan_swap (canon_v16 rewrite of the spatial_lan 5 paraphrase + the self-distilled swap-5 adapter) on
spatial_swap 5: held-out 10/30 vs frozen 0/30 (PROMOTED, v076; the adapter with the trained wording: 13/30). Composition of two
library entries learned on different perturbation types holds on held-out states of an unseen combination.
## 00:30 round 3 of iterated self-distillation: the verified students generate data on dev eps 0-19 (swap 5 adapter alone, swap 4
adapter + descend), pool with the teacher successes, retrain, verify.
## 00:50 BOOTSTRAPPING FROM ONE SUCCESS (spatial_swap 2): the adapter distilled from ONE teacher success (se_swap2_k1a, kb ep 0;
unseen eps 10-19 5/10) run on dev eps 0-9 with --save-obs: 7/10; retrained on those 7 + the original success (8 eps, 142 chunks,
300 steps; se_swap2_k1_boot): unseen eps 10-19 7/10 (from 5/10). One steered success -> 5/10 -> one round of the model's own
experience -> 7/10 (6 teacher successes: 9/10). Round 3 on swap 4/5 (students' own successes pooled: 14 / 20 eps) sent to
verification (kbdistil_r3_swap4_descend, kbdistil_r3_swap5).
## 01:00 swap 0 student (kbdistil_all_swap0 + descend) on dev eps 0-19: 1/20 - too weak to bootstrap; swap 0 stays with
carry_handback4 (8/30). VERIFIED round 3 swap 4 (kbdistil_r3_swap4_descend, 14 self-generated successes): held-out 10/30 = round 2
(10/30, 6 successes): more of the students' own data did not help on swap 4.
Held-out GATING ABLATIONS requested (paper target 2), same tracking and lever as dest_swap_kb (18/30): dest_swap_kb_fixeddose
(gated on holding, fixed dose, no feedback) and dest_swap_kb_always (lever on from the first chunk, fixed dose).
## E63 (lab/e63_knob_flow_steps.py): WHEN IN THE DENOISING the knobs act. Expert L0 MLP runs once per flow step (10 per chunk;
step 0 = t 1 pure noise, step 9 = t 0.1). Knob gain on unseen transport obs when applied only at a subset of steps:
           all   first1 first3 first5  last5  last3  last1 | single steps 0..9
  y        0.94  0.01   0.02   0.05    0.89   0.83   0.57  | .01 .01 .01 .01 .02 .02 .04 .07 .18 .57
  z        1.00  0.01   0.02   0.06    0.94   0.87   0.58  | .01 .01 .01 .01 .02 .03 .05 .09 .20 .58
  grip     1.11  0.00   0.00   0.02    1.03   0.96   0.73  | .00 .00 .00 .00 .00 .00 .01 .01 .05 .73
=> perturbations in the first half of the flow are erased by the later steps (the flow is contractive toward the policy's own
plan); the knobs act as a late output correction (last 3 steps ~90%). Consistent with E58 (the plan is re-read from the prefix at
every step) and with the closed-form knobs being a control input rather than a rewrite of the plan. Practical: a knob can be applied
at the last 3 flow steps only with ~90% of its effect.
## E64 (lab/e64_destination_flow_steps.py): the NATURAL destination is also read at the end of the flow. Goal-scene holding obs,
instruction A vs B (54 pairs with > 3 cm endpoint change); B's prefix KV cache swapped in for A's only at a subset of the 10 flow
steps (denoise_step patched). Fraction of the A -> B destination change: all steps 1.00 (sanity), first 1/3/5 steps 0.01/0.02/0.06,
last 5/3/1 0.94/0.82/0.40; single steps 0-9: .01 .01 .01 .01 .02 .03 .04 .08 .18 .40.
=> where the robot goes is decided in the last ~3-5 denoising steps, both when the policy reads it from the instruction (E64) and
when the closed-form knob overrides it (E63); the first half of the flow is instruction-independent and washed out. Interventions
on the action expert (knobs, cache edits) can be restricted to the last steps; the early steps carry a generic motion prior.
## 00:56 VERIFIED round 3 swap 5 (kbdistil_r3_swap5: 20 self-generated successes = teacher + round-1 student + the verified round-2
student's own successes on dev eps): held-out 18/30 vs frozen 0/30 (PROMOTED, v079); round 2 13/30. Learning curve of iterated
self-distillation on spatial_swap 5: 1 success 1/10 (dev) -> 5: 4/10 (dev) -> 10: 13/30 (held-out) -> 20: 18/30 (held-out).
On swap 4 the same step gave nothing (6 -> 14 successes: 10/30 -> 10/30). registry.json now points swap 5 to the round-3 adapter.
## E66 (lab/e66_adapter_flow_steps.py): the self-distilled adapter also acts at the END of denoising. LoRA switched on only at a
subset of the 10 flow steps (spatial_swap 2 holding chunks, unseen eps): first 5 steps 0.05 of its shift, last 5 0.81, last 3 0.63,
last 1 0.28; single steps .01 .01 .01 .01 .01 .02 .03 .05 .11 .28. Same profile as the knob (E63, slightly more spread) and the
instruction (E64): in this policy WHERE TO GO is set in the last ~5 of 10 flow steps by every route we found (reading the
instruction, the closed-form knob, the learned adapter); the first half of the flow is a generic, instruction-independent prior.
## 01:30 PANEL2 (tools/panel.py panel2 <version>: spatial_swap 4, 5, 9, eps 0-4; outputs/panel/<v>/panel2.json): frozen 0/15,
v056 8/15 (carry_handback4 everywhere), v080 8/15 (swap 5 -> self-distilled adapter round 2): identical per task (3, 2, 3). Five
dev episodes per task do not separate versions whose held-out results differ (swap 5: carry_handback2 8/30 vs adapter 13/30 vs
round 3 18/30); held-out verification is the evidence for this session's changes. (Caveat: the swap-5 adapters were trained on
successes from dev eps 0-19, which include the panel episodes.)
## 01:20 VERIFIED ablation: dest_swap_kb_always (lever on from the first chunk, fixed dose) spatial_swap 2 held-out 0/30 vs
dest_swap_kb (gated on holding, feedback) 18/30: WHEN the internal lever acts decides between 0 and 60%.
## 01:20 VERIFIED ablation: dest_swap_kb_fixeddose (gated on holding, FIXED dose = tracked offset, no feedback) held-out 0/30 vs
18/30 with feedback: the adaptive dose (feedback on the lever input) is necessary. Because the 'always' variant also had a fixed
dose (the feedback branch only runs in the gated mode), WHEN was not isolated: added dest_swap_kb_alwaysfb.py (lever on from the
first chunk with the SAME feedback/release): dev eps 10-19 1/10 vs gated 4/10; VERIFY requested. One-shot adapters (k1a, k1b) and
round 4 (swap 5) also queued for verification.
Held-out 2x2 so far (spatial_swap 2, same tracking + lever): gated+feedback 18/30 | gated+fixed 0/30 | always+fixed 0/30 |
always+feedback pending.
## E67 (lab/e67_descent_flow_steps.py): WHETHER to descend is decided earlier than WHERE to go. Failed-hover chunks (29, lever on);
the prefix computed with the virtual-frame state (E60) swapped in only at a subset of flow steps; planned z in the executed 10 steps:
none +0.6 cm, all -6.1, first 5 -1.5 (31% of the change), last 5 -4.6 (78%), last 3 -3.5 (61%), last 1 -1.4 (30%).
Compare E64 (destination: first 5 steps 6%, last 5 94%): the phase/descent decision has a substantial early-flow component, the
destination almost none. Structure of the action expert's flow: a coarse 'what to do now' (phase) forms over the whole flow, the
'where exactly' is filled in at the end.
## 01:45 VERIFIED ONE-SHOT: kbdistil_swap2_one_k1a (adapter from ONE self-generated kb success, dev 5/10) spatial_swap 2 held-out
16/30 vs frozen 0/30 (PROMOTED, v083). (k1b, the better dev one, pending; both were sent to avoid cherry-picking.)
## E68 DATA SOURCE FOR DISTILLATION, same recipe (expert q/v rank 8, 300 steps), unseen eps 10-19:
  task      teacher data (successes in eps 0-9)                               adapter alone   teacher on eps 10-19
  swap 2    internal knob controller dest_swap_kb (6)                         9/10            kb 4/10
  swap 2    program-carry hybrid carry_handback4 (9; hybrid 9/10 on eps 0-9)  2/10            -
  swap 7    carry_handback4 (4)                                               4/10            ch4 7/10
  swap 7    carry_handback4 RELABELLED (tools/relabel_distill.py: carry chunks  0/10           -
            labelled by the VLA's own knob-steered chunk, hand-back states restored)
  swap 4    session-1 carry_handback2 data (7), expert-only (session 1 both: 1/10)  2/10        -
=> the clean same-task comparison (swap 2) confirms the claim: the VLA's own steered actions distil (9/10 from 6) where more and
better hybrid successes do not (2/10 from 9). Hybrid data are not useless (swap 7 4/10), and E57's loss gap (0.58 vs 1.07) is the
likely reason. My internal relabelling of hybrid carries failed (0/10): for the ~26 cm moves of swap 7 the knob-steered chunk
from the program's states is not a good label (outside the knob's closed-loop range, cf. kb on swap 7 0/5).
## 01:40 VERIFIED: kbdistil_swap2_one_k1b (ONE success, kb ep 3; dev 8/10) held-out 19/30 (v084); with k1a 16/30: one-shot
self-distillation from a single steered success gives 16-19/30 held-out on spatial_swap 2 (6 successes: 28/30; frozen 0/30).
VERIFIED round 4 swap 5 (kbdistil_r4_swap5, 29 successes, 500 steps): 15/30 (round 3 18/30, round 2 13/30): plateau ~15-18/30.
Held-out curve on spatial_swap 5 by number of self-generated successes: 10 -> 13/30, 20 -> 18/30, 29 -> 15/30.
## 01:45 VERIFY requested for swap_bank.py (retrieval-based reuse) on spatial_swap 2 AND on the TRAINED layout libero_spatial 2
(same instruction): held-out evidence that the bank helps on the swap and leaves the trained layout at frozen level.
## 01:55 VERIFIED: dest_swap_kb_alwaysfb (lever on from the first chunk, SAME feedback and release) held-out 0/30. Full held-out
2x2 on spatial_swap 2 (same tracking, same 8-knob lever; paper target 2):
                     feedback (adaptive dose)    fixed dose
  gated on holding   18/30 (dest_swap_kb)         0/30 (dest_swap_kb_fixeddose)
  always on          0/30 (dest_swap_kb_alwaysfb) 0/30 (dest_swap_kb_always)
WHEN the internal lever acts (only while holding: the shared planar code would otherwise move the reach, E41) and HOW STRONGLY
(dose corrected from the state) are both necessary; either ablation alone drops 18/30 to 0/30.
## 02:00 tools/curve.py -> notes/curve.md: HELD-OUT learning curve from INDEX.md (best promoted held-out result per task so far):
25 tasks verified since session 1; frozen total 119/750; library now 509/750 with 21 tasks above the frozen VLA (session 2 end:
see the v055 row; session 3 added swap 2 20->28, swap 5 8->18, + composition/one-shot rows).
## 02:10 ch4_adapter.py (carry_handback4 + the swap-4 self-distilled adapter attached): spatial_swap 4 eps 10-19 5/10 = carry_handback4
alone 5/10 (same eps): no gain from stacking the adapter on the hybrid (the hybrid's program carry and virtual frame already supply
what the adapter learned).
## 02:20 E69 MINIMAL SUFFICIENT ADAPTER (lab/e69_minimal_adapter.py; same 6 kb successes, same recipe, layer/target-restricted LoRA):
  config                    params   offline shift (E50)   sim unseen eps 10-19 (frozen 0/10)
  all layers q,v            322,560  0.65                  9/10 (kbdistil_swap2)
  all layers v only         107,520  0.69                  8/10
  all layers q only         215,040  0.61                  -
  odd (cross-attn) q,v      148,480  0.62                  -
  even (self-attn) q,v      174,080  0.70                  -
  layers 0,11,13,14 q,v      80,640  0.62                  8/10
  L11 q,v                    18,560  0.45                  7/10
  L11 v only                  5,120  0.29                  -
=> a 19k-parameter adapter on ONE layer - expert L11, the cross-attention layer that reads destination words (E23) - relearns the
new layout at 7/10; the full adapter spreads the correction (E62) but does not need to. VERIFY requested (kbdistil_swap2_L11.py).
Also 02:15: 'laundering' hybrid data through a student (swap 7 raw-hybrid adapter run on dev eps 0-9): 0/10 successes, nothing to
retrain on; dropped.
## 02:20 VERIFIED swap_bank.py (AdapterBank, retrieval from VLM-L2 agentview tokens; descend assist with an adapter):
  TRAINED layout libero_spatial 2 (same instruction): held-out 27/30 vs frozen 23/30 (p 0.15, not different: NO HARM - the
  bank leaves the frozen VLA untouched when the image says 'trained layout')
  spatial_swap 2: held-out 22/30 vs frozen 0/30 (PROMOTED, v088; the adapter alone, without retrieval/assist, 28/30)
=> retrieval-gated reuse is safe on the source layout and effective on the swapped one, decided from the network's own activations.
## 02:30 E63 IN CLOSED LOOP: dest_swap_kb_late.py = dest_swap_kb with the knob lever added only at the LAST 3 of the 10 flow steps:
spatial_swap 2 eps 10-19 7/10 vs 4/10 with the lever at every step (same eps). Restricting the intervention to where the plan is
set (E63/E64) loses nothing and may help (it leaves the early, instruction-independent prior alone). VERIFY requested (kb 18/30).
## 02:45 late-step lever on the other swap tasks (same eps 10-19 as the recorded kb runs): swap 5 5/10 (kb 5/10), swap 4 3/10 (1/10),
swap 0 1/10 (1/10); with swap 2 7/10 (4/10): 16/40 vs 11/40 overall, never worse. Restricting the internal lever to the last 3 flow
steps is a free improvement candidate (held-out pending on swap 2).
## 02:50 VERIFIED: kbdistil_swap2_L11 (LoRA on ONE expert layer, L11 q/v, 18,560 params; same 6 successes) spatial_swap 2 held-out
17/30 vs frozen 0/30 (PROMOTED, v090; full 322,560-param adapter 28/30). The destination-reading cross-attention layer alone
carries enough of the learned layout for 57% held-out success.
## 03:00 VERIFIED dest_swap_kb_late (lever at the last 3 flow steps only) spatial_swap 2 held-out 15/30 vs dest_swap_kb 18/30: the
dev difference (7/10 vs 4/10) was noise. Conclusion: restricting the lever to the last 3 flow steps keeps its effect (as E63
predicts: ~90%) but does not improve it. kb_late on swap 7 / 9 (eps 10-19): 0/10, 1/10 (large shifts stay out of reach).
## 03:10 E70 (lab/e70_minimal_rank.py): rank sweep of the minimal adapter (same 6 successes, offline fraction of the lever shift):
L11 q,v rank 1 (2,320 params) 0.09, rank 2 0.16, rank 4 0.31, rank 8 (18,560) 0.45 (sim 7/10, held-out 17/30); layers 0,11,13,14
rank 1 (10,080 params) 0.50. A rank-1 correction spread over 4 layers beats a rank-8 correction in one layer: the learned
destination needs a few independent directions per layer or a few layers, not one rank-one fact (contrast the lexical facts of
session 1, which were rank-one-ish at VLM L1). Not sim-tested.
## 02:30 PANEL v092: 41/80 (v071 40, v056 40, v033 35, frozen 5). notes/panel.md updated.

## 02:30 SESSION 3 STATE (read notes/SUMMARY.md session-3 block first; synthesis in knowledge/action_expert.md)
Verified this session (held-out, frozen 0/30): spatial_swap 2: kbdistil_swap2 28/30 (self-distilled adapter, 6 successes),
dest_swap_kb 18/30 (internal 8-knob controller), one-shot adapters 16/30 and 19/30, single-layer L11 adapter 17/30, swap_bank 22/30
(and 27/30 vs frozen 23/30 on the TRAINED layout: no harm); spatial_swap 5: round-3 adapter 18/30 (13/30 round 2, 15/30 round 4),
composition with the paraphrase 10/30; spatial_swap 4: adapter + descend 10/30 (round 3 10/30). Held-out ablations on swap 2:
gated+feedback 18/30 vs fixed dose 0/30, always on 0/30, always on + feedback 0/30; lever at the last 3 flow steps 15/30.
Held-out curve (notes/curve.md): frozen 119/750 -> 509/750 over 25 perturbed tasks.
Mechanisms: 8 closed-form action knobs at expert L0 (E42); success on contact -> descent gate with ~10 cm capture radius (E54,
E60, E61); the destination is read from the prefix by cross-attention, not in the MLP stream (E58), and set in the last ~5 of 10
flow steps by every route (E63, E64, E66); distillability = the teacher's actions are the VLA's own (E68: 9/10 vs 2/10 same task).
Nothing of mine is running. Registry (auto.py): spatial_swap 2 -> kbdistil_swap2_expert, 5 -> kbdistil_r3_swap5_expert.
## 02:45 E70 in sim: rank-1 adapter on expert layers 0, 11, 13, 14 (10,080 params; offline 0.50) spatial_swap 2 eps 10-19: 4/10
(L11 rank 8, 18.6k params: 7/10; full 323k: 9/10). PITFALL found on the way: a first run gave 0/10 because the loader used the
default alpha 16 (scale 16 for rank 1) while training used alpha = 2 x rank (scale 2): adapters with rank != 8 must store 'alpha'
in their json (adapter_min.py now reads it; E70 jsons patched). Size ladder (sim, unseen eps): 323k 9/10 > 108k (all v) 8/10 =
81k (4 layers r8) 8/10 > 19k (L11 r8) 7/10 > 10k (4 layers r1) 4/10.
## 03:00 E71 (lab/e71_closed_form_edit.py): CLOSED-FORM, TRAINING-FREE WEIGHT EDIT for the new layout (control view in weight space).
Minimum-norm dW of expert L11 self_attn.v_proj (320 x 320; in this cross-attention layer it maps the prefix's cached values, incl.
the instruction, into the expert) from the Jacobian of the chunk endpoint w.r.t. W on teacher (kb) observations, target = the lever's
shift. v1 (13 high holding obs, x/y only): |dW|/|W| 0.15, offline 1.01 (fit obs) / 0.98 (UNSEEN eps) of the lever shift, but SIM
0/10 (grasp fine, then x overshoot 4-8 cm and hover). v2 (49 obs: all holding chunks with the lever's x/y shift and zero z/grip
change + reach chunks with zero change): |dW|/|W| 0.63, offline 0.78 unseen; SIM spatial_swap 2 eps 10-19 2/10; + descend assist
(adapter_ra.py COMPOSITE=swap2_L11v_closedform_v2 ASSIST=descend PLANCHECK=0 RA_ADAPTER=none) 3/10 (frozen 0/10; trained L11 adapter
7/10, full 9/10). => a single closed-form matrix edit, no gradient training, moves the destination in closed loop, but the linear
fit on a few states does not match a trained adapter; offline 'fraction of the lever shift' is again an optimistic proxy (third
time: merged composite, rank-1 loader bug aside). Composites saved: library/composites/swap2_L11v_closedform{,_v2}.pt.
## 03:15 E71 follow-ups (spatial_swap 2, eps 10-19, frozen 0/10): 3 Gauss-Newton steps (residual 0.95 -> 0.17, offline unseen 0.93):
SIM 1/10, + descend 2/10. On-policy refit (E71b, lab/e71b_onpolicy_edit.py: teacher states + 136 states visited by the v2-edited
model, targets = frozen endpoint + lever shift; |dW| ~ |W|): + descend 3/10. The closed-form single-matrix edit plateaus at 2-3/10
whatever the fit (trained single-layer adapter 7/10, full 9/10): a linear, state-wise endpoint fit does not capture what the trained
adapter learns over whole trajectories (the descent and the approach). Line closed.
## 03:25 RETRIEVAL-GATE ABLATION (paper targets 2/3): the swap-2 adapter attached WITHOUT the bank's retrieval on the TRAINED layout
libero_spatial 2 (same instruction), eps 10-19: 0/10 vs frozen 10/10 (same eps, 10-step chunks). With retrieval (swap_bank.py) the
trained layout stayed at 27/30 held-out (frozen 23/30) while the swap got 22/30. A memorised-layout adapter is harmful outside its
layout; the internal-signal gate (VLM-L2 image tokens) is what makes reuse safe.
## 03:40 PHASE-SWITCHED ADAPTER (adapter_ra.py PHASE_GATE=1: LoRA B zero until holding, then on; + descend assist), eps 10-19:
spatial_swap 4 (kbdistil_all_swap4; in-sample eps for this adapter, same for both arms): phase-gated 2/10 vs always on 6/10;
spatial_swap 2 (kbdistil_swap2, unseen eps): 9/10 vs 9/10. Opposite of the knob lever (always on 0/30 vs gated 18/30 held-out):
the adapter learned a whole-trajectory behaviour (incl. the reach into the drawer on swap 4) and switching it on mid-task disrupts
it, whereas the lever is a pure destination shift that must be kept out of the reach. WHEN to intervene depends on what the
intervention encodes.
## 03:15 VERIFIED: closedform_swap2_descend (E71 training-free min-norm edit of expert L11 v_proj from 49 teacher observations, as a
composite, + descend assist) spatial_swap 2 held-out 7/30 vs frozen 0/30 (p 0.005, PROMOTED, v096). Ladder on spatial_swap 2
(held-out): closed-form one-matrix edit 7/30 < one-success adapter 16-19/30 ~ single-layer adapter 17/30 ~ internal controller
18/30 < full adapter from 6 successes 28/30.
## 03:20 E71c (lab/e71c_closed_form_task.py, TASK=5): the training-free closed-form edit of expert L11 v_proj on spatial_swap 5, fit
from only 3 teacher successes (eps 3, 6, 8; 18 observations incl. reach states with zero change; |dW|/|W| 0.56; offline 0.82 of the
lever shift on unseen eps) + descend assist: unseen eps 10-19 5/10 (frozen 0/10; trained adapter from 5 successes 4/10 dev).
VERIFY requested (closedform_swap5_descend.py).
## 03:22 VERIFIED: closedform_swap5_descend (training-free closed-form edit of ONE matrix from 3 teacher successes + descend) spatial_swap 5
held-out 10/30 vs frozen 0/30 (PROMOTED, v098; carry_handback2 8/30; trained adapters 13/30 (10 successes), 18/30 (20)).
Training-free closed-form layout edits: spatial_swap 2 7/30, spatial_swap 5 10/30 held-out.
## 03:25 END OF SESSION 3 WORK (driver deadline ~04:08). Nothing of mine running, no pending VERIFY files. Start the next session from
notes/SUMMARY.md (session-3 block) and knowledge/action_expert.md.


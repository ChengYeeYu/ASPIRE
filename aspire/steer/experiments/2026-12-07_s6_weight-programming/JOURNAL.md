# SESSION 6 (2026-12-07 11:37-) WEIGHT PROGRAMMING / META-LEARNING IN WEIGHT SPACE (internal-only rule)
## 11:40 start. Harness: scripts/adapt.py --internal, --demos K (LIBERO-90 replayed demos: 6 saved chunk starts + 60 actions each),
built-in demolora (rank-8 expert q/v LoRA, 300 steps, lr 1e-4). No session-6 results yet. Plan: (1) demolora --demos 1 panel
(12 libero_90 meta-train tasks, held-out 20-29) as the baseline to beat; (2) offline: one-demo adapters for all 63 libero_90
meta-train tasks (E102), offline score = action error on the task's OTHER demos (library/tools/wspace.py); (3) task-delta
anatomy (layers, rank, shared directions); (4) meta-learned prior in weight space (multi-task adapter trained on other scenes
-> zero-shot; prior as init for one-demo fit; basis of task adapters + coefficients), leave-scene-out validation.
Validation scenes (meta-train, kept out of the prior for honest numbers): KITCHEN_SCENE1 (6-10), KITCHEN_SCENE6 (33, 34),
LIVING_ROOM_SCENE3 (55-59), STUDY_SCENE1 (73-76).
## E102 ONE-DEMO ADAPTERS FOR 58 libero_90 META-TRAIN TASKS (lab/e102_task_adapters.py; baseline recipe = demolora; ~25 s each;
library/adapters/s6_task/l90_<t>_d0.pt; outputs/s6/e102.json). Offline score = mean |pred - executed| / action std over the first
10 actions of every saved chunk start of the task's OTHER demos (fixed noise seed; tools/wspace.score): frozen 0.590, one-demo
adapter 0.465, on its own demo 0.250 -> it mostly memorises (6 chunk starts per demo).
## s6_demolora1 = THE BASELINE (scripts/adapt.py --entry demolora --demos 1 --internal, held-out 20-29, frozen10 in brackets):
 0: 10/10 (0) | 6: 4 (1) | 9: 5 (0) | 18: 0 (0) | 27: 0 (0) | 33: 0 (2) | 36: 0 (0) | 47: 2 (3) | 57: 2 (1) | 71: 4 (0) |
 74: 6 (0) | 87: 0 (0)  => 33/120 vs frozen 7/120. 0 adaptation episodes, 4-16 min per task incl. evaluation.
 Offline vs sim: weakly related (33: offline 0.79 -> 0.60 yet sim 2 -> 0).
## E104 ANATOMY OF A ONE-DEMO TASK DELTA (lab/e104_delta_anatomy.py, 58 adapters, expert q/v rank 8):
 - every layer moves, q 0.38-0.59 (largest L0 and L15), v 0.21-0.28; effective rank of a slot 2-7 of 8: the v projections of the
   ODD (cross-attention) layers use more rank (6-7) than the even (self-attention) ones (3-5);
 - a SHARED component: cosine(task delta, mean delta) 0.40, ||mean|| = 0.40 of a task delta; pairwise cosine same scene 0.21,
   other scene 0.14;
 - after removing the mean the task deltas have a FLAT spectrum (first 5 PCs 20%, 20 PCs 52% of 57): no low-dimensional task basis
   at the one-demo level (each delta is mostly task/demo-specific; part of that is overfitting noise).
## E103 MULTI-TASK PRIOR IN WEIGHT SPACE DOES NOT TRANSFER TO NEW SCENES (lab/e103_prior.py, leave-scene-out: 47 tasks / 122
demos of 10 scenes train one rank-16 expert q/v LoRA; 16 tasks of the 4 validation scenes):
 offline error frozen 0.520 | one demo from scratch 0.445 | PRIOR ZERO-SHOT 0.663 (worse than frozen) | prior + 1 demo 0.482.
 First run (lora.train: fixed example order, batch 1) was worse (0.710): the trainer forgets earlier tasks on many-task data ->
 tools/wspace.fit_mt (shuffled, accumulated batches, cosine lr). Even with it, the prior is worse than frozen on its own TRAIN
 tasks' demos (e.g. task 0 0.84 vs 0.75): a shared low-rank change cannot hold 47 scene-specific trajectories (rank 16, 600x8
 examples) and its average moves every scene the wrong way. => across scenes, behaviour does not live in a shared weight
 direction; zero-shot transfer to new scenes through a weight prior is negative.
## E105 ONE-DEMO RECIPES, offline (12 tasks, lab/e105_recipe.py; base = 0.452): odd (cross-attention) layers only 0.445 (half the
parameters), rank 2 0.454, v only 0.467, even (self-attention) layers only 0.474, shuffled batched 200x4 0.471, 100 steps 0.472,
800 steps 0.442. All within noise: the task change is LOW-RANK (rank 2 = rank 8) and sits at least as well in the
cross-attention layers (the layers that read the prefix: instruction + image KV) as everywhere.
## E107 META-LEARNED INPUT SUBSPACE (shared A from 47 other-scene task adapters, fit B only): first 4 val tasks shared 0.466,
random fixed A 0.446, full LoRA 0.470 -> no gain from the shared subspace (killed early: GPU contention, see below).
## 13:40 OPERATIONS: offline GPU jobs during an adaptation run slowed episodes to ~100 s (3 processes on the GPU): s6_v6 task 6
practice round (a0 4/10 on eps 0-9) was killed at 15 min (scores as frozen; rerun later). adapt.py v6 now sizes practice rounds
from measured s/episode; no GPU experiments while an adaptation child runs.
## E106 WHERE A ONE-DEMO TASK LIVES (lab/e106_layer_local.py, 6 tasks, adapter on ONE expert layer, q/v rank 8; fraction of the
all-layer offline gain): L0 0.11, L1 0.24, L2 0.20, L3 0.31, L4 0.39, L5 0.60, L6 0.57, L7 0.55, L8 0.51, L9 0.53, L10 0.52,
L11 0.61, L12 0.53, L13 0.67 ... -> the task change is carried by the MIDDLE/LATE expert layers; one late layer gives ~60% of it,
the first layers (where the session-3 motion knobs act) little.
## s6_v6 (demo -> a0, practice in rounds of 6-8 episodes, recompile, keep the best by practice tally), held-out 20-29:
 first version (recompile from scratch with the shuffled recipe on demo + own wins, always replace): 9 0/10 (demolora 5),
 33 0/10 (0). v6b (recompile FROM the current adapter, keep by tally): 71 3/10 (demolora 4), 74 4/10 (6; practice on dev eps:
 a0 7/8, a1 4/6, a2 6/6 -> held-out 4/10: held-out 10-episode numbers are noisy). No gain over demolora -> stopped.
## E109 OPEN-LOOP DEMO REPLAY FROM OTHER INITIAL STATES (programs/templates/replay_program.py: on_step returns the demo's action
t, then the frozen VLA; adaptation-only data generator): demo 0 of libero_90 9 7/8, 18 8/8 (demolora 0/10 held-out!), 36 2/8
(demolora 0/10). LIBERO's initial-state variation is small, so ONE demonstration becomes many successful trajectories with
real observations in ~1.5 min of simulation. -> adapt.py v7: replay (12 episodes) -> compile demos + replays (400 steps) ->
practise/recompile (v6b) on the remaining 8 episodes. Running as s6_v7 on the 12-task panel.
## s6_v7 (12 replays -> compile 400 steps -> practise 8), held-out 20-29 vs demolora1: 9 3/10 (5), 18 2/10 (0), 36 0/10 (0).
 Task 18: 12/12 replays succeeded but the adapter went 0/8 in practice: it follows the demo's coarse path, then ends 7 cm off in x
 and 5 cm too high at the grasp (frying-pan handle); the task needs ~1 cm precision.
## E110 TRACKING TEACHER + DART LABELS (programs/templates/track_program.py; outputs/s6/track; libero_90 18, eps 0-7):
 executed = demo action + KP*(reference eef - eef) + OU noise; saved label = clean corrective action.
 - reference = demo eef at chunk starts, linearly interpolated, look-ahead 2 steps: 4/8 even without noise (velocity bias);
   same-time error KP 8: 5/8; the interpolated path is 1-2 cm off the open-loop path, enough to fail this task.
 - reference = per-step eef of successful open-loop replays (recorded by the program): noise 0 8/8, noise 0.2 4/8.
 - compiled (400 steps, lr 1e-4, baseline recipe), dev eps 12-19: A demo + 8 clean tracking runs 1/8; B + 8 noisy 0/8.
 - WHY: the adapter is UNDERFIT on more data. Offline error (wspace.score) on its own training runs: A 0.337 (the demo-only LoRA,
   never trained on them, 0.372; frozen 0.573); B on its noisy corrective runs 0.412 = frozen 0.421: the corrective labels are
   not learned at all. 400 steps over 17 episodes x 16 chunks = ~1.5 passes per chunk (one-demo LoRA: ~19). This also explains
   why v7's replays (more data at the same steps) did not beat one demo.
 - same data, shuffled batched recipe (fit_mt accum 4): lr 1e-3 300 steps (82 s) train-noisy 0.266 / held-out noisy runs 0.296;
   lr 3e-4 600 steps 0.267/0.301; baseline recipe 1200 steps 0.322/0.333. Sim, dev eps 12-19: C (demo + clean + noisy, mt lr 1e-3)
   1/8; Cc (demo + clean only, same recipe) 2/8 (+1/4 on 12-15 with --save-obs). Cc's failures follow the path and arrive 2-4 cm
   high and 2-5 cm off in x at the grasp: the hover-above-target mode of sessions 3-4. DART corrective labels did not help here.
## E108 RESULT (lab/e108_transfer.py, 37 tasks in 10 scenes, offline error on demos): own adapter on its other demos -0.124 vs
 frozen; task A's adapter on scene-mate task B +0.035 (HURTS; helps in 36% of 198 pairs). Gain correlates weakly with instruction
 word overlap (r 0.26); positive transfers are tasks sharing the same grasp (book right under->on shelf 0.36, butter back->front
 drawer 0.16). Instruction swap (A's adapter on A's demos, B's instruction): error rises by 0.064 of the 0.124 gain => a one-demo
 adapter is about HALF instruction-conditional (keyed on the words), half an unconditional scene/trajectory bias.
## s6_v8 = v7 + E110 recipe for replays/recompiles (adapt_v7.py kept): 12-task panel running (held-out 20-29).
 Prepared lab/e111_prior_fit.py = E103 with lr 1e-3 (E103's prior was worse than frozen even on its TRAIN tasks: underfit, lr 1e-4,
 600 x 8 examples ~ 2 passes) - run after the panel.
## 17:00 OPERATOR REDIRECT: v8 is better fine-tuning; from now on WEIGHT PROGRAMMING (understand the internals, write the task into
the weights by hand / in closed form; report every programmed result next to demolora and v8).
## E112 INSTRUCTION -> VALUE ASSOCIATIONS AS RANK-ONE EDITS (lab/e112_instr_assoc.py; outputs/s6/e112.json):
 In the expert's cross-attention layers (odd L) v_proj maps the VLM's cached prefix values (64 + 64 image tokens, 48 language, 1
 state; 320-d) into what the action tokens read. Edit dW_L = u_L k_L^T: key k = C^-1 kbar / (kbar^T C^-1 kbar), kbar = mean
 language-token value of the task's instruction at L, C = second moment of all prefix tokens of 63 tasks x 2 obs (22k tokens) ->
 writes u on this instruction's words. u_L (320 numbers) fitted to ONE demo (flow loss, Adam lr 1e-2, 200 x 4, 32 s), 8 odd layers
 = 2560 numbers (rank-8 LoRA q/v: ~150k).
 (a) DISSECTION (task 9, relative change |dW x|/|W x| of the odd-layer v outputs): trained adapters write mostly on the IMAGE
   tokens, especially the wrist camera: v8 adapter L15 img 0.45 / wrist 0.67 / lang 0.17, L1 0.18/0.30/0.09, L3 0.23/0.38/0.10;
   demolora the same pattern at 1/3 the size (L15 0.15/0.20/0.09). The trained task change = how the expert READS THE IMAGES.
 (b) offline error on held-out demos 1-2 (frozen / demolora / association): 9 0.555/0.474/0.484, 6 0.708/0.536/0.540,
   71 0.441/0.388/0.379, 74 0.451/0.485/0.520, 0 0.753/0.472/0.485, 18 0.561/0.373/0.381; mean 0.578/0.455/0.465.
   => an instruction-keyed value written in 8 rank-one edits carries as much of the one-demo task as a LoRA, offline.
   Specificity (scene-mates with their own instruction, change vs frozen): mostly +0.00-0.05, but minimal pairs LEAK: 6 (bottom
   drawer) -> 7 (top drawer) +0.19, 74 -> 75 +0.22, 71 (red mug) -> 72 (white mug) +0.09: the mean-over-words key is shared by
   instructions differing in one word. Running KEYMODE=lang (C = other instructions' word tokens).
## s6_v8 panel so far (held-out 20-29; demolora1 in brackets): 18 2 (0), 9 6 (5), 36 3 (0), 6 7 (4), 71 10 (4), 74 6 (6), 0 4 (10),
 27 1 (0), 33 1 (0), 47 8 (2).
## s6_v8 FINAL (held-out 20-29; demolora1 / frozen10): 18 2 (0/0), 9 6 (5/0), 36 3 (0/0), 6 7 (4/1), 71 10 (4/0), 74 6 (6/0),
 0 4 (10/0), 27 1 (0/0), 33 1 (0/2), 47 8 (2/3), 57 8 (2/1), 87 3 (0/0) => 59/120 vs demolora 33/120 vs frozen 7/120 (20 episodes:
 12 replays + 8 practice that never changed the program). Better FINE-TUNING (data x recipe), the reference for weight programming.
 Regression on task 0 (10 -> 4): the replay-trained adapter is worse there than the one-demo LoRA (practice 4/8 too).
## E112b key whitened against other instructions' words (KEYMODE=lang): leak 6->7 +0.19 -> +0.12, 74->75 +0.22 -> +0.17; target
 held-out 6 0.540 -> 0.549, 74 0.520 -> 0.499. Partial fix: the minimal-pair words still share most of the mean key.
## E112 IN THE SIMULATOR = s6_assoc1 (adapt_assoc.py: tools/compile_assoc.py from demo 0, key mode 'all', 0 episodes; held-out
 20-29; demolora1 / v8 / frozen10): 9 3 (5/6/0), 6 4 (4/7/1), 71 2 (4/10/0), 0 9 (10/4/0), 18 0 (0/2/0), 74 5 (6/6/0),
 47 1 (2/8/3), 57 3 (2/8/1), 36 0 (0/3/0), 27 0 (0/1/0), 33 0 (0/1/2), 87 0 (0/3/0) => 27/120 vs demolora 33 vs v8 59 vs frozen 7.
 The programmed edit = 2560 fitted numbers (+ 2560 closed-form key numbers) vs 322,560 for the rank-8 LoRA (126x fewer): it
 recovers 77% of the LoRA's simulator gain (+20 vs +26 successes), the same fraction as offline (80%, 63 tasks: frozen 0.543,
 demolora 0.428, association 0.452).
## E113 ZERO-SHOT VALUES (lab/e113_values.py: the association fitted on every libero_90 meta-train task, 63 x 35 s;
 lab/e113_predict.py): STRUCTURE of the 63 values (8 x 320): not low-dimensional (top 5 PCs 27%, top 20 62% of the centred
 variance), shared mean (cos to mean 0.46), cos same verb 0.21 = different verb 0.20, same scene 0.29. => the value written on the
 instruction's words is a SCENE-specific motion correction, not a verb/skill code.
 Leave-scene-out (16 tasks of the 4 validation scenes, error on all their demos, own key + predicted value): frozen 0.531 | mean
 value 0.553 | ridge(kbar -> u) 0.552 | softmax kNN 0.584 | nearest neighbour 0.633: every predictor HURTS (as E103 for the LoRA
 prior). Zero-shot transfer of a written task to a new scene fails also in this 2560-d programmed space.
## E114 ANATOMY OF v8's ADAPTER (lab/e114_v8_anatomy.py; dense per-slot deltas through hooks, held-out demos 1-2), task 9:
 frozen 0.555, full 0.462 | q only 0.452 | v only 0.435 | odd layers 0.439 | even layers 0.443 | rank 1 per slot 0.442 | rank 2
 0.448 | L15 alone 0.543 | L1 alone 0.540 | odd-layer v on image tokens only 0.501, agentview 0.517, wrist 0.534, language 0.513,
 state 0.535. => massively REDUNDANT: any half of the adapter (q or v, odd or even layers) or its rank-1 truncation carries the
 whole effect; a single layer does not. The behavioural change is low-dimensional and reachable from many places.
## E116 IS A ONE-DEMO TASK A BIAS? (lab/e116_bias.py, steerlib/wprog.Vec: ONE 720-number vector added to the expert residual after
 layer L, every action token and flow step, NO key, fitted to demo 0; held-out demos 1-2; frozen / demolora / association / vec):
 9 0.555/0.474/0.484/L7 0.477 (L11 0.541, L15 0.572, L3+7+11 0.483); 6 0.708/0.536/0.540/L7 0.543 (L11 0.558, L15 0.708);
 71 0.441/0.388/0.379/L7 0.420. => a one-demo task is mostly a constant BIAS of the action expert written at its MIDDLE (L7);
 late layers cannot carry it (cf. E106 where a full LoRA on one late layer could). Simulator panel s6_vec7 queued.
 E116 all 6 tasks (frozen/demolora/assoc/vec L7/vec L3+7+11): 0 0.753/0.472/0.485/0.604/0.505, 74 0.451/0.485/0.520/0.472/0.549,
 18 0.561/0.373/0.381/0.497/0.452; MEAN 0.578/0.455/0.465/0.502/0.488. CORRECTION: "mostly a bias" holds for 9 and 6 only; on
 average one 720-number vector recovers 62% of the one-demo LoRA's gain, three 73%, the instruction-keyed association 91%:
 tasks 0 and 18 need a state-dependent change (the association's attention to the instruction words varies with the state).
## E113 leave-task-out within a known scene (47 tasks; a new goal in a scene whose other tasks have values): frozen 0.603 |
 mean of scene-mates 0.604 | ridge 0.601 | kNN 0.627 | NN 0.652: nothing transfers between goals of the same scene either.
## s6_assocrep (adapt_assoc_rep.py: 12 open-loop replays + association fitted on demo + successful replays, 300 steps; same data as
 v8): 9 5/10 (assoc from the demo 3, demolora 5, v8 6), 6 4/10 (4, 4, 7).


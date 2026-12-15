# The action expert of smolvla_libero: how it plans, where it can be steered (session 3, E42-E68)

Evidence numbers refer to `notes/JOURNAL.md` (session 3) and the scripts in `notes/lab/e4*.py`, `e5*.py`, `e6*.py`.

## 1. A linear control interface at the first expert layer
- Adding a vector v to expert layer 0's MLP output (all 50 action tokens, every flow step) changes 8 features of the predicted chunk
  linearly and almost independently: endpoint x, y, z (50 steps), rotation rx, ry, rz and gripper (first 10 steps), speed.
  The Jacobian is shared across observations (cos 0.9 for x/y/z/grip, 0.7-0.85 rotations), full rank, and its pseudo-inverse gives
  8 closed-form knobs with gain 0.86-1.10 on unseen tasks and scenes, cross-talk < 0.1 (E42, E42b). Knobs on the executed 10 steps
  exist too (gain 0.88-0.94, E49). L4/L8 work similarly; L0 is the cleanest.
- The knobs are DENSE: ~256 of 2048 L0 neurons are needed for 90% of a knob; one neuron carries 1-5% (E55). The "gripper neuron"
  #1855 (E28) releases but moves the arm 22-25 cm; the closed-form gripper knob releases with 0.6 cm side effect (E44).
- Knobs compose additively with LoRA adapters (E45: gain kept, additivity error < 10%).
- Library: `tools/knobs/knobs.py` (load / vector / install / predict / features / build).

## 2. The plan is not carried where the knobs act
- The memorised destination is NOT in the expert MLP stream: patching the L0/L4/L8 MLP output of another instruction reproduces
  0% of its destination change (E58). The destination is re-read from the instruction's prefix KV by cross-attention.
- WHEN: where the robot goes is set in the LAST ~3-5 of the 10 flow-matching steps - by the instruction (prefix KV swapped at the
  last 5 steps: 94%; first 5: 6%; E64), by the knob (last 3 steps 83-96%, E63) and by a learned adapter (last 5 steps 81%, E66).
  Early flow steps carry an instruction-independent prior that later steps wash out. WHETHER to descend (phase) has a larger early
  component (first 5 steps 31%, E67).
- So the knobs are a control input that overrides the plan at the output end of the flow, not a rewrite of the plan.

## 3. Placing: success on contact, a descent gate with a capture radius
- LIBERO's 'On' succeeds as soon as the HELD object touches the target: the gripper is closed at every success, frozen VLA included
  (E54). The placing bottleneck of swapped layouts is the DESCENT, not the release.
- The VLA plans the place descent only when its proprio state is within ~10 cm of its memorised place point (75-84% within 9 cm,
  32% at 13-20 cm, 0% beyond 20 cm; E61); trained-layout images also restore it (E60). A lever that moves only the hand to a moved
  plate leaves the state 'elsewhere' -> hover. Fixes: virtual-frame state (hybrids), z knob when stalled (descend assist), or an
  adapter that re-memorises the place point.
- The gripper plan (release) is a global phase judgement (E43), counts down 10 steps per 10-step re-plan in distribution and
  freezes in swap hovers (E47); it is a switch, not a linear clock (E48).

## 4. What a self-distilled adapter learns
- Trained on the internal controller's own successes (the VLA's actions, only its destination steered), a rank-8 expert q/v LoRA
  re-memorises the new place point for that instruction (shift present with trained-layout images, halved with another instruction;
  E52). Its correction is spread over all expert layers, mostly in the VALUE projections (v 0.66 vs q 0.28; L11 - the
  destination-reading cross-attention layer - among the largest), and acts at the end of the flow (E62, E66).
- Distillability depends on how close the teacher's actions are to the policy's: same task and recipe, internal-controller data
  9/10 vs program-carry hybrid data 2/10 (E68; frozen-VLA loss on the carries 0.58 vs 1.07, E57).
- Sample efficiency (spatial_swap 2): 1 success -> 16/30 and 19/30 held-out, 6 -> 28/30; spatial_swap 5: 10 -> 13/30, 20 -> 18/30.
- Minimal adapter: LoRA on ONE layer, expert L11 q/v (18.6k params, the destination-reading cross-attention layer), relearns the
  layout: 17/30 held-out (full adapter 28/30, E69).
- In closed loop the knob lever can be restricted to the last 3 flow steps: held-out 15/30 vs 18/30 at all steps (n.s.).
- Adapters that encode the SAME correction must not be summed (merged composite overshoots: 1/10, E59 + sim).
- An AdapterBank can pick the right adapter (or none) from VLM-L2 agentview-token activations, un-pooled (30/30, E53/E56).

## 5. Closed-form weight edits (E71, partial)
- The pseudo-inverse idea of E40/E42 also works in weight space: a minimum-norm edit of expert L11's value projection, computed from
  the endpoint Jacobian on ~50 teacher observations, moves the predicted destination on unseen episodes (0.78-0.98 of the lever
  shift offline) without any training; in closed loop with the descend assist: 7/30 (swap 2) and 10/30 (swap 5, fit from 3 successes) held-out (trained adapters
  13-28/30).

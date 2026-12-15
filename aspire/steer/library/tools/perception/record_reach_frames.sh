# Record per-chunk agentview frames (first 8 chunks, 10-step replanning, frozen VLA, episode 0) of trained tasks for
# counterfactual-layout arms: record_reach_frames.sh <suite> <out name>   -> library/tools/perception/assets/references/reach_frames_<name>.npz
S=$1; N=$2
for t in 0 1 2 3 4 5 6 7 8 9; do
  .venv/bin/python scripts/pipeline/run_program.py --program outputs/controls/frozen10.py --suite $S --task $t --episodes 0 --save-obs --out outputs/meta5/rec_$S/$t 2>&1 | tail -1
done
.venv/bin/python - "$S" "$N" <<'PY'
import sys, numpy as np
S, N = sys.argv[1:]
out = {f"{S}__{t}": np.load(f"outputs/meta5/rec_{S}/{t}/episode_0.npz")["agentview_image"][:8] for t in range(10)}
np.savez_compressed(f"library/tools/perception/assets/references/reach_frames_{N}.npz", **out); print({k: v.shape for k, v in out.items()})
PY

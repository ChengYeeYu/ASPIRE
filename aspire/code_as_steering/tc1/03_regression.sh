#!/bin/bash
### TC1: regression check after the 2026-12-15 restructure: the flattened entry programs still score like before (1 GPU) ###
# Run from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && sbatch tc1/03_regression.sh
# Optional held-out check of the verification path (adds one row to library/INDEX.md, ~30 min more):
#   VERIFY=1 sbatch tc1/03_regression.sh
#
# library/auto.py dispatches *_swap -> tools/place_memory/run_place_bank.py and *_lan -> tools/language/run_canon.py.
# References (held-out 20-49, library/INDEX.md): place_bank8 on libero_spatial_swap 2 26/30, canon_v12 on libero_spatial_lan 7
# 24/30, frozen 0/30 on both. On 10 development episodes expect roughly >= 6/10 (swap 2) and >= 5/10 (lan 7).
# Both rewrites are in tools/language/assets/canon_cache.json: no Llama download.
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=180
#SBATCH --job-name=steer-regress
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -euxo pipefail
module load cuda/12.6

STEER_ROOT="${STEER_ROOT:-$HOME/ASPIRE-steer/aspire/code_as_steering}"
EPISODES="${EPISODES:-0-9}"                       # development episodes only (0-19)
cd "$STEER_ROOT"
export HF_HOME="$HOME/.cache/huggingface"
export MUJOCO_GL=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
PY=.venv/bin/python

score() {   # successes / episodes from a summary.json
  $PY -c "import json,sys; e=json.load(open(sys.argv[1]))['episodes']; print(f\"{sum(x['success'] for x in e)}/{len(e)}\")" "$1"
}

for st in "libero_spatial_swap 2" "libero_spatial_lan 7"; do
  set -- $st
  echo "== library/auto.py on $1 $2, episodes $EPISODES"
  $PY scripts/pipeline/run_program.py --program library/auto.py --suite "$1" --task "$2" --episodes "$EPISODES" --trace
done

echo "== RESULTS (development episodes $EPISODES)"
echo "auto.py libero_spatial_swap 2: $(score outputs/programs/auto/libero_spatial_swap__2/summary.json)   (held-out ref 26/30)"
echo "auto.py libero_spatial_lan 7:  $(score outputs/programs/auto/libero_spatial_lan__7/summary.json)   (held-out ref 24/30)"
grep -h '"auto"\|"place_bank"\|"instruction"' outputs/programs/auto/libero_spatial_lan__7/episode_0.json 2>/dev/null | head -5 || true

if [ "${VERIFY:-0}" = "1" ]; then
  echo "== held-out verification of auto.py on libero_spatial_swap 2 (episodes 20-49, frozen vs program)"
  $PY scripts/pipeline/verify.py --program library/auto.py --suite libero_spatial_swap --task 2
  tail -2 library/INDEX.md
fi
echo "== STEER REGRESSION DONE"

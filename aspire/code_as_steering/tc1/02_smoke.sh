#!/bin/bash
### TC1: steer smoke test = frozen SmolVLA vs one promoted program on a few development episodes (1 GPU) ###
# Run from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && sbatch tc1/02_smoke.sh
# Override:  SUITE=libero_goal_lan TASK=7 EPISODES=0-4 PROGRAM=library/tools/language/run_canon.py sbatch tc1/02_smoke.sh
# Expected on libero_goal_lan 7 (held-out reference, library/INDEX.md): frozen 1/30, canon_rewrite (an early
# version of run_canon) 29/30. run_canon loads Llama-2-7B on a cache miss (tools/language/assets/canon_cache.json).
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=60
#SBATCH --job-name=steer-smoke
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -euxo pipefail
module load cuda/12.6

STEER_ROOT="${STEER_ROOT:-$HOME/ASPIRE-steer/aspire/code_as_steering}"
SUITE="${SUITE:-libero_goal_lan}"
TASK="${TASK:-7}"
EPISODES="${EPISODES:-0-4}"                       # development episodes only (0-19); 20-49 are held out
PROGRAM="${PROGRAM:-library/tools/language/run_canon.py}"

cd "$STEER_ROOT"
export HF_HOME="$HOME/.cache/huggingface"
export MUJOCO_GL=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
PY=.venv/bin/python

nvidia-smi
$PY -c "import torch; print('cuda available:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "== frozen VLA on $SUITE $TASK, episodes $EPISODES"
$PY scripts/pipeline/run_program.py --program none --suite "$SUITE" --task "$TASK" --episodes "$EPISODES" --trace --save-obs

echo "== $PROGRAM on $SUITE $TASK, episodes $EPISODES"
$PY scripts/pipeline/run_program.py --program "$PROGRAM" --suite "$SUITE" --task "$TASK" --episodes "$EPISODES" --trace

echo "== outputs"
ls outputs/programs/none/"${SUITE}__${TASK}" | head
echo "== STEER SMOKE DONE"

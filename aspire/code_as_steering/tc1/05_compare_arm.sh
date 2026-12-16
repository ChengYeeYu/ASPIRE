#!/bin/bash
### TC1: one arm of the library-transfer comparison (1 GPU, the whole 6 h job) ###
# Run from the steer checkout, after tc1/04_compare_prep.sh, with the SAME TARGETS and HOURS for both arms
# (tc1/submit_compare.sh queues prep -> seed -> library). TARGETS defaults to outputs/compare_targets.txt (written by prep):
#   ARM=seed    sbatch tc1/05_compare_arm.sh
#   ARM=library sbatch tc1/05_compare_arm.sh     # after the seed job ends
#   ARM=seed TARGETS='libero_10_lan:1 libero_object_lan:4 libero_object_swap:2' sbatch tc1/05_compare_arm.sh   # own choice
# The research agent (claude, unattended, in tmux) works HOURS on the targets from its arm's library; the driver verifies every
# program it submits on held-out episodes 20-49 against the frozen VLA. Arms live in $ROOT/$CMP_NAME/<arm>/, outside the repository.
# An arm that exists is resumed from its JOURNAL.md (only to recover a crashed job: a resumed arm gets HOURS more).
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=48G
#SBATCH --time=360
#SBATCH --job-name=steer-cmparm
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -euxo pipefail
module load cuda/12.6

STEER_ROOT="${STEER_ROOT:-$HOME/ASPIRE-steer/aspire/code_as_steering}"
: "${ARM:?set ARM=seed or ARM=library}"
CMP_NAME="${CMP_NAME:-mixed}"
HOURS="${HOURS:-5}"                                # agent budget (whole hours); the last 50 min are for the last verifications
ROOT="${ROOT:-$HOME/steer_compare}"
PERM="${PERM:-auto}"
cd "$STEER_ROOT"
TARGETS="${TARGETS:-$(cat outputs/compare_targets.txt 2>/dev/null || true)}"
[ -n "$TARGETS" ] || { echo "== FAIL: no TARGETS and no outputs/compare_targets.txt (run tc1/04_compare_prep.sh)"; exit 1; }
echo "== arm $ARM, targets: $TARGETS, $HOURS h"
export HF_HOME="$HOME/.cache/huggingface"
export MUJOCO_GL=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PATH="$HOME/.local/bin:$PATH"
unset ANTHROPIC_API_KEY

command -v tmux && command -v claude
nvidia-smi
# stop 50 min after the agent's deadline at the latest, so that the job ends before the 6 h wall and prints its results
# shellcheck disable=SC2086
timeout $((HOURS * 3600 + 3000)) .venv/bin/python scripts/agent/compare_library.py --name "$CMP_NAME" --version current \
  --hours "$HOURS" --arms "$ARM" --root "$ROOT" --permission-mode "$PERM" --targets $TARGETS || echo "== stopped by timeout"

echo "== RESULTS of arm $ARM"
cat "$ROOT/$CMP_NAME/$ARM/library/INDEX.md" 2>/dev/null || echo "(no verified program)"
tail -5 "$ROOT/$CMP_NAME/$ARM/outputs/explore.log"
echo "== STEER COMPARE ARM $ARM DONE"

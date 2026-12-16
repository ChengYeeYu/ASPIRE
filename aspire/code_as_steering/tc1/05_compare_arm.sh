#!/bin/bash
### TC1: one arm of the library-transfer comparison (1 GPU, the whole 6 h job) ###
# Run from the steer checkout, after tc1/04_compare_prep.sh, with the SAME TARGETS and HOURS for both arms:
#   T='libero_10_lan:1 libero_object_lan:4 libero_object_swap:2'      # a mix: one or two per reserved suite
#   ARM=seed    TARGETS="$T" sbatch tc1/05_compare_arm.sh
#   ARM=library TARGETS="$T" sbatch tc1/05_compare_arm.sh     # after the seed job ends
# The research agent (claude, unattended, in tmux) works HOURS on the targets from its arm's library; the driver verifies every
# program it submits on held-out episodes 20-49 against the frozen VLA. Arms live in $ROOT/$NAME/<arm>/, outside the repository.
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
: "${TARGETS:?set TARGETS, e.g. TARGETS=\"libero_10_lan:1 libero_object_lan:4 libero_object_swap:2\"}"
NAME="${NAME:-mixed}"
HOURS="${HOURS:-4}"                                # agent budget; the rest of the 6 h is for the last verifications
ROOT="${ROOT:-$HOME/steer_compare}"
PERM="${PERM:-auto}"
cd "$STEER_ROOT"
export HF_HOME="$HOME/.cache/huggingface"
export MUJOCO_GL=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PATH="$HOME/.local/bin:$PATH"
unset ANTHROPIC_API_KEY

command -v tmux && command -v claude
nvidia-smi
# shellcheck disable=SC2086
.venv/bin/python scripts/agent/compare_library.py --name "$NAME" --version current --hours "$HOURS" --arms "$ARM" \
  --root "$ROOT" --permission-mode "$PERM" --targets $TARGETS

echo "== RESULTS of arm $ARM"
cat "$ROOT/$NAME/$ARM/library/INDEX.md" 2>/dev/null || echo "(no verified program)"
tail -5 "$ROOT/$NAME/$ARM/outputs/explore.log"
echo "== STEER COMPARE ARM $ARM DONE"

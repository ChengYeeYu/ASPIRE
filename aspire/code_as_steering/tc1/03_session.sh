#!/bin/bash
### One session: one agent, one task, one arm ###
# scripts/plan.py prints the full command, e.g.  RUN=main PHASE=ablation ARM=lib SUITE=libero_10_lan TASK=3 FROZEN=0/10 sbatch tc1/03_session.sh
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=48G
#SBATCH --time=360
#SBATCH --signal=B:USR1@240
#SBATCH --job-name=abl-session
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source tc1/env.sh
: "${RUN:?}" "${PHASE:?}" "${ARM:?}" "${SUITE:?}" "${TASK:?}" "${FROZEN:?}"
export_branch "$ARM"
SESSION="$ABL_HOME/runs/$RUN/${PHASE}__${SUITE}__${TASK}__${ARM}"
if [ -f "$SESSION/code_path" ]; then CODE=$(cat "$SESSION/code_path"); fi      # a continued session keeps its code
if [ "$ARM" = nolib ]; then
  LIBRARY="$ABL_HOME/empty_library"
elif [ "$PHASE" = heldout ] && [ "$RUN" != dry ]; then
  LIBRARY="$ABL_HOME/runs/$RUN/library_merged"
  [ -d "$LIBRARY" ] || { echo "== FAIL: merge the lessons first (tc1/04_merge.sh)"; exit 1; }
else
  LIBRARY="$CODE/library"
fi
echo "== $RUN $PHASE $ARM $SUITE $TASK on $(hostname), code $CODE, library $LIBRARY"
code=0
run_python "$CODE/scripts/session.py" --run "$RUN" --phase "$PHASE" --arm "$ARM" --suite "$SUITE" --task "$TASK" --frozen "$FROZEN" \
  --library "$LIBRARY" --commit "$COMMIT" || code=$?
[ -f "$SESSION/state.json" ] && [ ! -f "$SESSION/code_path" ] && echo "$CODE" > "$SESSION/code_path"
echo "== EXIT $code (0 finished, 75 submit the same command again, 1 needs attention)"
exit $code

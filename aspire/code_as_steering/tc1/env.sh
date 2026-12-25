# Sourced by every job. Exports the arm's branch as plain files: no git history reaches a session.
set -euo pipefail
module load cuda/12.6
export JOB_END=$(( $(date +%s) + ${JOB_MINUTES:-350} * 60 ))       # 10 min before the 6 h wall
export ABL_HOME="${ABL_HOME:-$HOME/ablation}"
export REPO="${REPO:-$HOME/ASPIRE-steer}"
export ABL_VENV="${ABL_VENV:-$REPO/aspire/code_as_steering/.venv}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 MUJOCO_GL=egl
unset ANTHROPIC_API_KEY
PY="$ABL_VENV/bin/python"
mkdir -p "$ABL_HOME/code" "$ABL_HOME/empty_library"

export_branch() {                                                   # export_branch <lib|nolib> -> sets CODE and COMMIT
  COMMIT=$(git -C "$REPO" rev-parse "origin/ablation-$1")
  CODE="$ABL_HOME/code/$1-${COMMIT:0:10}"
  if [ ! -e "$CODE/.complete" ]; then
    rm -rf "$CODE"; mkdir -p "$CODE"
    git -C "$REPO" archive "$COMMIT" aspire/code_as_steering | tar -x -C "$CODE" --strip-components=2
    touch "$CODE/.complete"
  fi
}

run_python() {                                                      # SLURM's early warning reaches the control script
  "$PY" "$@" & local pid=$!
  trap 'kill -TERM $pid 2>/dev/null' TERM USR1
  local code=0
  while :; do
    code=0; wait $pid || code=$?
    kill -0 $pid 2>/dev/null || break
  done
  wait $pid 2>/dev/null || code=$?
  return $code
}

#!/bin/bash
### TC1: unattended LIBERO fix loop for ONE task with Claude Code (1 GPU, 6 h) ###
# Resubmit the same command until the .out ends with "== TASK DONE"; every step resumes from disk.
#   SUITE=libero_goal_swap TASK=put_the_bowl_on_the_stove sbatch scripts/tc1/setup/05_fixloop.sh
# Run ONE of these jobs at a time: tasks share the skill library.
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=16
#SBATCH --mem=60G
#SBATCH --time=360
#SBATCH --job-name=aspire-fixloop
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -uo pipefail
module load cuda/12.6

: "${SUITE:?set SUITE, e.g. SUITE=libero_goal_swap}"
: "${TASK:?set TASK, e.g. TASK=put_the_bowl_on_the_stove}"
WALL_MIN="${WALL_MIN:-360}"                              # keep equal to --time
DEADLINE=$(( $(date +%s) + WALL_MIN * 60 - 900 ))        # stop 15 min early so logs/transcripts close cleanly

cd "$HOME/ASPIRE/aspire/sim"
export ASPIRE_ROOT="$PWD"
export PYTHON_ROOT="$(cd ../.. && pwd)"
export HF_HOME="$HOME/.cache/huggingface"
export UV_CACHE_DIR="/tmp/$USER/uv" UV_LINK_MODE=copy   # NFS home has no file locking
export MUJOCO_GL=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PATH="$HOME/.local/bin:$PATH"                     # uv + claude live here
export DISABLE_AUTOUPDATER=1
export BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=900000   # one failed replay takes ~6-7 min

PY=.venv-libero/bin/python3
TASK_DIR="outputs/libero_fix_loop/$SUITE/$TASK"
mkdir -p "$TASK_DIR/attempts" outputs/working_codes logs

progress() { PYTHONPATH="$PYTHON_ROOT" $PY scripts/libero/gen_progress.py --print | grep -F "$TASK" || true; }
promotion() { .venv/bin/python3 scripts/libero/record_skill_promotion.py "$@" --suite "$SUITE" --task "$TASK"; }

# Headless Claude Code, bounded by the job deadline. Prompt comes on stdin; stream-json log goes to $1.
run_claude() {
  local log="$1"; shift
  local budget=$(( DEADLINE - $(date +%s) ))
  if (( budget < 600 )); then echo "== less than 10 min left, not starting claude"; return 124; fi
  echo "== claude $* (budget ${budget}s) -> $log"
  timeout --signal=TERM --kill-after=120 "$budget" \
    claude -p --verbose --output-format stream-json \
      --dangerously-skip-permissions --disallowedTools "Bash(git push:*)" \
      ${CLAUDE_MODEL:+--model "$CLAUDE_MODEL"} "$@" >> "$log" 2>&1
}

echo "== $SUITE/$TASK on $(hostname), job ${SLURM_JOB_ID:-?}"
command -v claude >/dev/null || { echo "== claude not found in ~/.local/bin"; exit 1; }

# --- perception: SAM3 + GraspNet + PyRoKi share the single V100 with the simulator ---
export ASPIRE_PERCEPTION_PYTHON=$PY
export SAM3_GPU=0 GRASPNET_GPU=0 SIM_GPU=0
bash scripts/common/start_perception_servers.sh --no-molmo --gpu-sam3 0 --gpu-graspnet 0
for i in $(seq 1 60); do
  s=""; for p in 8114 8115 8116; do s="$s $p:$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:$p/health)"; done
  echo "$s"; [[ "$s" != *":000"* ]] && break; sleep 10
done
[[ "$s" == *":000"* ]] && { echo "== perception servers did not come up"; exit 1; }
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "== progress before: $(progress)"

# --- Stage 1: explore + debug dev seeds 51-65 (Claude). Done = stage1_summary.txt exists. ---
if [[ ! -f "$TASK_DIR/stage1_summary.txt" ]]; then
  PROMPT="$TASK_DIR/stage1_prompt.md"
  cat > "$PROMPT" <<EOF
You are the Stage 1 fix-loop worker for ONE task, running unattended in a SLURM batch job on the
NTU TC1 cluster. No human will answer questions: never stop to ask; make the protocol-compliant
choice and note it in findings.md.

SUITE: $SUITE
TASK:  $TASK
GPU:   0
TASK_DIR: $TASK_DIR

Approved TC1 deviations from the worker protocol below:
1. Single V100. SAM3/GraspNet/PyRoKi already run on GPU 0 (ports 8114-8116) and your replays also
   use GPU 0 (CUDA_VISIBLE_DEVICES=0). Never start or stop the servers. If they are down, write the
   reason to $TASK_DIR/stage1_error.txt and stop.
2. /tmp is wiped when the job ends. Instead of /tmp/fix_attempt.py, /tmp/fix_test_* and
   /tmp/repl_out, keep code in $TASK_DIR/attempts/ and replay outputs under
   outputs/libero_fix_loop_debug/.
3. The job is killed at a wall-time limit and restarted later. Keep durable state on disk: after
   every replay append one line to $TASK_DIR/attempts/ledger.md
   (seed | attempt # | code file | output dir | reward). On a (re)start read ledger.md and existing
   outputs first and continue from there; per-seed attempt counts carry over.
4. Run each replay as its own Bash call (one seed per call, timeout 600000 ms). No background commands.
5. Last step, after findings.md: write the "What to Return" summary to $TASK_DIR/stage1_summary.txt.
   The job script treats that file as "Stage 1 finished".
6. Do not edit .claude/libero/skills/, do not run seeds 1-50, do not git commit or push.

Before starting, read CLAUDE.md, .claude/libero/CLAUDE.md and .claude/libero/api-reference.md.

---- worker protocol ----
EOF
  sed -n '/TEMPLATE START/,/TEMPLATE END/p' .claude/libero/fix-loop/subagent-prompt.md >> "$PROMPT"

  SID_FILE="$TASK_DIR/.stage1_session_id"
  LOG="$TASK_DIR/claude_stage1.jsonl"
  rc=1
  if [[ -f "$SID_FILE" ]]; then
    t0=$(date +%s)
    echo "The previous batch job ended at its time limit. Perception servers were restarted. Re-read $TASK_DIR/attempts/ledger.md and the files on disk, then continue Stage 1 where you left off under the same instructions." \
      | run_claude "$LOG" --resume "$(cat "$SID_FILE")"
    rc=$?
    # resume failed immediately (e.g. transcript missing) -> fresh session that rebuilds state from disk
    if (( rc != 0 && rc != 124 && $(date +%s) - t0 < 120 )); then rm -f "$SID_FILE"; fi
  fi
  if [[ ! -f "$SID_FILE" ]]; then
    SID=$(cat /proc/sys/kernel/random/uuid); echo "$SID" > "$SID_FILE"
    run_claude "$LOG" --session-id "$SID" < "$PROMPT"
    rc=$?
  fi
  echo "== stage 1 claude exit $rc"
  if [[ ! -f "$TASK_DIR/stage1_summary.txt" ]]; then
    echo "== Stage 1 not finished yet. Progress: $(progress)"
    echo "== RESUBMIT: SUITE=$SUITE TASK=$TASK sbatch scripts/tc1/setup/05_fixloop.sh"
    exit 0
  fi
fi
cat "$TASK_DIR/stage1_summary.txt"

# --- Skill promotion (Claude edits .claude/libero/skills, recorder snapshots + patches it) ---
if ! promotion verify >/dev/null 2>&1; then
  promotion begin || echo "== begin skipped (promotion for this task already open)"
  run_claude "$TASK_DIR/claude_promotion.jsonl" <<EOF
You are the fix-loop coordinator doing ONE step: skill promotion for SUITE=$SUITE TASK=$TASK,
unattended in a batch job (never stop to ask). \`record_skill_promotion.py begin\` has already run.
1. Read CLAUDE.md and section "6. Update skills" of .claude/libero/fix-loop/main-agent-prompt.md.
2. Read $TASK_DIR/findings.md (and skim $TASK_DIR/fix_code.py for real code snippets).
3. Promote only generalizable, Stage 1-supported patterns into .claude/libero/skills/*.md,
   following that section's format and routing rules. Do not read trace.json, code.py, keyframes,
   or any held-out (seeds 1-50) output.
4. Run: .venv/bin/python3 scripts/libero/record_skill_promotion.py finish --suite $SUITE --task $TASK
   adding --reason "<why>" if you changed nothing.
Do not run begin or verify, do not touch other tasks' outputs, do not git commit or push.
EOF
  promotion verify || { echo "== skill promotion not recorded; RESUBMIT to retry"; exit 0; }
fi

# --- Stage 2: held-out seeds 1-50 (plain script, resumes per seed) ---
budget=$(( DEADLINE - $(date +%s) ))
if (( budget > 600 )); then
  timeout --signal=TERM "$budget" $PY scripts/libero/run_fix_loop_validation.py \
    --suite "$SUITE" --task "$TASK" --gpu 0 \
    --fix-code "$TASK_DIR/fix_code.py" \
    --output-dir outputs/libero_fix_loop_eval \
    --seeds $(seq 1 50) --resume
  echo "== stage 2 exit $?"
fi

# --- Report ---
PYTHONPATH="$PYTHON_ROOT" $PY scripts/libero/gen_progress.py >/dev/null
echo "== progress after: $(progress)"
[[ -f "$TASK_DIR/initial_code.py" ]] && git diff --no-index --stat "$TASK_DIR/initial_code.py" "$TASK_DIR/fix_code.py"
cat "$TASK_DIR/validation_result.json" 2>/dev/null && { echo "== TASK DONE"; exit 0; }
echo "== held-out eval not complete. RESUBMIT: SUITE=$SUITE TASK=$TASK sbatch scripts/tc1/setup/05_fixloop.sh"

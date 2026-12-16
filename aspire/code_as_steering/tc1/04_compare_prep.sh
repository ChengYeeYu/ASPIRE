#!/bin/bash
### TC1: prepare the library-transfer comparison on the reserved suites (1 GPU, ~2.5-3 h) ###
# Run from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && sbatch tc1/04_compare_prep.sh
# 1. preflight: tmux, claude, and a claude call in the permission mode the unattended agent will use (PERM, default auto)
# 2. snapshot of the current library (the grown arm's library version)
# 3. frozen SmolVLA on every task of SUITES (default: the three suites no session touched) and of their trained suites
#    (libero_10, libero_object), development episodes 0..EPISODES-1 -> outputs/baseline/ (copied into both arms)
# 4. leak check (*_lan only): is a paraphrase written anywhere in the seed or the grown library? (*_swap keeps the trained
#    wording, so the check does not apply.)
# 5. targets: per suite, the task the perturbation breaks most (trained success - perturbed success; no leak) ->
#    outputs/compare_targets.txt, read by tc1/05_compare_arm.sh when TARGETS is not set.
# With TARGETS set (suite:task ...), steps 3-4 cover only those tasks and their trained versions (~1 h), and step 5 is skipped.
# Whole chain in one go: tc1/submit_compare.sh
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=300
#SBATCH --job-name=steer-cmpprep
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -euxo pipefail
module load cuda/12.6

STEER_ROOT="${STEER_ROOT:-$HOME/ASPIRE-steer/aspire/code_as_steering}"
PERM="${PERM:-auto}"
SUITES="${SUITES:-libero_10_lan libero_object_lan libero_object_swap}"
EPISODES="${EPISODES:-5}"           # enough to tell 0-1/5 from 4-5/5; held-out verification measures the rest
cd "$STEER_ROOT"
export HF_HOME="$HOME/.cache/huggingface"
export MUJOCO_GL=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PATH="$HOME/.local/bin:$PATH"
PY=.venv/bin/python

echo "== 1. preflight"
command -v tmux || { echo "== FAIL: no tmux on this node"; exit 1; }
command -v claude && claude --version
( unset ANTHROPIC_API_KEY; timeout 300 claude -p --model claude-opus-5-5 --permission-mode "$PERM" "Reply with the single word OK" )
echo "== preflight OK (permission mode $PERM)"

echo "== 2. library snapshot"
$PY -c "from harness.versions import snapshot; print('grown library version:', snapshot('library-transfer comparison'))"

TARGETS="${TARGETS:-}"
if [ -n "$TARGETS" ]; then
  SUITES=$(for t in $TARGETS; do echo "${t%%:*}"; done | sort -u | tr "\n" " ")
  echo "== 3. frozen VLA on the targets $TARGETS and their trained versions, development episodes 0-$((EPISODES - 1))"
  for t in $TARGETS; do
    s="${t%%:*}"                                   # libero_10_lan:1 -> libero_10_lan, trained libero_10, task 1
    $PY scripts/pipeline/baseline.py --suites "$s" "${s%_*}" --tasks "${t##*:}" --episodes "$EPISODES"
  done
else
  TRAINED=$(for s in $SUITES; do echo "${s%_*}"; done | sort -u | tr "\n" " ")
  echo "== 3. frozen VLA on $SUITES and on the trained $TRAINED, development episodes 0-$((EPISODES - 1))"
  # shellcheck disable=SC2086
  $PY scripts/pipeline/baseline.py --suites $SUITES $TRAINED --episodes "$EPISODES"
fi

echo "== 4. leak check, 5. targets"
SUITES="$SUITES" TARGETS="$TARGETS" $PY - <<'PY'
import io, json, os, random, subprocess, tarfile
from pathlib import Path
repo = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
seed = subprocess.run(["git", "archive", "f44248d", "aspire/steer/library"], cwd=repo, capture_output=True, check=True).stdout
with tarfile.open(fileobj=io.BytesIO(seed)) as t:
    seed_text = " ".join(t.extractfile(m).read().decode(errors="ignore") for m in t.getmembers() if m.isfile()).lower()
grown_text = " ".join(p.read_text(errors="ignore") for p in Path("library").rglob("*")
                      if p.is_file() and p.suffix in (".md", ".py", ".json", ".jsonl", ".txt")).lower()
base = lambda suite, i: json.loads(Path(f"outputs/baseline/{suite}__{i}.json").read_text())
print(f"{'suite':<20} {'task':>4} {'trained':>7} {'frozen':>6} {'gap':>5}  {'in seed':>7} {'in grown':>8}  instruction")
targets = []
for suite in os.environ["SUITES"].split():
    rows = []
    for f in sorted(Path("outputs/baseline").glob(f"{suite}__*.json"), key=lambda p: int(p.stem.split("__")[1])):
        b = json.loads(f.read_text())
        trained = base(suite.rsplit("_", 1)[0], b["task_id"])["success_rate"]
        s = b["instruction"].lower().strip()
        seed, grown = (s in seed_text, s in grown_text) if suite.endswith("_lan") else (None, None)
        gap = trained - b["success_rate"]
        print(f"{suite:<20} {b['task_id']:>4} {trained:>7.2f} {b['success_rate']:>6.2f} {gap:>5.2f}  {str(seed):>7} {str(grown):>8}  "
              f"{b['instruction']}")
        if not seed and not grown:
            rows.append((gap, b["task_id"]))
    if rows:
        best = max(g for g, _ in rows)
        targets.append(f"{suite}:{random.Random(0).choice([i for g, i in rows if g == best])}")   # ties: fixed random pick
print("gap = trained success - perturbed success (what the perturbation breaks); a leaked wording is never chosen")
if os.environ.get("TARGETS"):
    print("fixed TARGETS:", os.environ["TARGETS"], "(check: gap > 0 and 'in grown' not True for each)")
else:
    Path("outputs/compare_targets.txt").write_text(" ".join(targets) + "\n")
    print("TARGETS:", " ".join(targets))
PY
echo "== COMPARE PREP DONE. Targets: ${TARGETS:-$(cat outputs/compare_targets.txt)}"

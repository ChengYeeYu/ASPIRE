#!/bin/bash
### TC1: prepare the library-transfer comparison on the reserved suites (1 GPU, ~1.5-2 h) ###
# Run from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && sbatch tc1/04_compare_prep.sh
# 1. preflight: tmux, claude, and a claude call in the permission mode the unattended agent will use (PERM, default auto)
# 2. snapshot of the current library (the grown arm's library version)
# 3. frozen SmolVLA on every task of SUITES (default: the three suites no session touched), development episodes
#    0..EPISODES-1 -> outputs/baseline/ (copied into both arms)
# 4. leak check (*_lan only): is a paraphrase written anywhere in the seed or the grown library? (*_swap keeps the trained
#    wording, so the check does not apply.)
# Then pick a mix of targets (low frozen success, no leak, one or two per suite) for tc1/05_compare_arm.sh.
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=180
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

echo "== 3. frozen VLA on $SUITES, development episodes 0-$((EPISODES - 1))"
# shellcheck disable=SC2086
$PY scripts/pipeline/baseline.py --suites $SUITES --episodes "$EPISODES"

echo "== 4. leak check"
SUITES="$SUITES" $PY - <<'PY'
import io, json, os, subprocess, tarfile
from pathlib import Path
repo = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
seed = subprocess.run(["git", "archive", "f44248d", "aspire/steer/library"], cwd=repo, capture_output=True, check=True).stdout
with tarfile.open(fileobj=io.BytesIO(seed)) as t:
    seed_text = " ".join(t.extractfile(m).read().decode(errors="ignore") for m in t.getmembers() if m.isfile()).lower()
grown_text = " ".join(p.read_text(errors="ignore") for p in Path("library").rglob("*")
                      if p.is_file() and p.suffix in (".md", ".py", ".json", ".jsonl", ".txt")).lower()
print(f"{'suite':<20} {'task':>4} {'frozen':>6}  {'in seed':>7} {'in grown':>8}  instruction")
for suite in os.environ["SUITES"].split():
    for f in sorted(Path("outputs/baseline").glob(f"{suite}__*.json"), key=lambda p: int(p.stem.split("__")[1])):
        b = json.loads(f.read_text())
        s = b["instruction"].lower().strip()
        seed, grown = (str(s in seed_text), str(s in grown_text)) if suite.endswith("_lan") else ("n/a", "n/a")
        print(f"{suite:<20} {b['task_id']:>4} {b['success_rate']:>6.2f}  {seed:>7} {grown:>8}  {b['instruction']}")
print("targets: low frozen success; on *_lan 'in grown' must be False (True = the grown library already holds that wording)")
PY
echo "== COMPARE PREP DONE. Next: ARM=seed TARGETS='libero_10_lan:<a> libero_object_lan:<b> libero_object_swap:<c>' sbatch tc1/05_compare_arm.sh"

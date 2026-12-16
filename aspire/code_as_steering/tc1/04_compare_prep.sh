#!/bin/bash
### TC1: prepare the library-transfer comparison on libero_10_lan (1 GPU, ~1.5 h) ###
# Run from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && sbatch tc1/04_compare_prep.sh
# 1. preflight: tmux, claude, and a claude call in the permission mode the unattended agent will use (PERM, default auto)
# 2. snapshot of the current library (the grown arm's library version)
# 3. frozen SmolVLA on every libero_10_lan task, development episodes 0-9 -> outputs/baseline/ (copied into both arms)
# 4. leak check: is any libero_10_lan instruction written anywhere in the seed or the grown library?
# Then pick the targets (low frozen success, no leak) for tc1/05_compare_arm.sh.
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=150
#SBATCH --job-name=steer-cmpprep
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -euxo pipefail
module load cuda/12.6

STEER_ROOT="${STEER_ROOT:-$HOME/ASPIRE-steer/aspire/code_as_steering}"
PERM="${PERM:-auto}"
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

echo "== 3. frozen VLA on libero_10_lan, development episodes 0-9"
$PY scripts/pipeline/baseline.py --suites libero_10_lan --episodes 10

echo "== 4. leak check"
$PY - <<'PY'
import io, json, subprocess, tarfile
from pathlib import Path
repo = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
seed = subprocess.run(["git", "archive", "f44248d", "aspire/steer/library"], cwd=repo, capture_output=True, check=True).stdout
with tarfile.open(fileobj=io.BytesIO(seed)) as t:
    seed_text = " ".join(t.extractfile(m).read().decode(errors="ignore") for m in t.getmembers() if m.isfile()).lower()
grown_text = " ".join(p.read_text(errors="ignore") for p in Path("library").rglob("*")
                      if p.is_file() and p.suffix in (".md", ".py", ".json", ".jsonl", ".txt")).lower()
print(f"{'task':>4} {'frozen':>6}  {'in seed':>7} {'in grown':>8}  instruction")
for i in range(10):
    b = json.loads(Path(f"outputs/baseline/libero_10_lan__{i}.json").read_text())
    s = b["instruction"].lower().strip()
    print(f"{i:>4} {b['success_rate']:>6.2f}  {str(s in seed_text):>7} {str(s in grown_text):>8}  {b['instruction']}")
print("targets: low frozen success, 'in grown' False (True = the grown library already holds that wording: drop that task)")
PY
echo "== COMPARE PREP DONE. Next: ARM=seed TARGETS='libero_10_lan:<a> libero_10_lan:<b>' sbatch tc1/05_compare_arm.sh"

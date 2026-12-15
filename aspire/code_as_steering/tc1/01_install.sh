#!/bin/bash
### TC1: install the Code-as-Steering env (aspire/code_as_steering/.venv) from the sim env (CPU only, no GPU) ###
# Needs: ~/ASPIRE/aspire/sim/.venv-libero from aspire/sim/scripts/tc1/setup/02_install.sh (branch ChengYeeYu).
# Run from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && mkdir -p logs && sbatch tc1/01_install.sh
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32G
#SBATCH --time=90
#SBATCH --job-name=steer-install
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err

set -euxo pipefail
module load cuda/12.6

SIM_ROOT="${SIM_ROOT:-$HOME/ASPIRE/aspire/sim}"
STEER_ROOT="${STEER_ROOT:-$HOME/ASPIRE-steer/aspire/code_as_steering}"
cd "$STEER_ROOT"

# home is NFS without file locking: uv cache + tmp on the node's local /tmp (wiped between jobs)
export UV_CACHE_DIR="/tmp/$USER/uv" UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
export TMPDIR="/tmp/$USER/tmp"; mkdir -p "$UV_CACHE_DIR" "$TMPDIR"
export HF_HOME="$HOME/.cache/huggingface"
export PATH="$HOME/.local/bin:$PATH"

[ -x "$SIM_ROOT/.venv-libero/bin/python" ] || { echo "== no $SIM_ROOT/.venv-libero: run the sim 02_install.sh first"; exit 1; }

# a copy of the sim env (torch, LIBERO-PRO, robosuite); the original is not touched.
# Editable installs (libero, robosuite) still point at $SIM_ROOT/cap/third_party: same submodule commits on both branches.
# NFS home: ownership cannot be preserved (cp -a fails with "Permission denied"); copy into .venv.partial first so that an
# interrupted copy is never taken for a complete one.
if [ ! -d .venv ]; then
  rm -rf .venv.partial
  cp -a --no-preserve=ownership "$SIM_ROOT/.venv-libero" .venv.partial
  mv .venv.partial .venv
fi

# same as ../setup_env.sh, but with the cu126 torch the TC1 sim env uses (exp0's constraints.txt pins cu128)
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
  -c tc1/constraints_tc1.txt "lerobot[smolvla]==0.6.1" peft

# weights used by the smoke test: the policy, its VLM backbone (also canon's language-model scorer)
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("lerobot/smolvla_libero", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"):
    print("==", repo, snapshot_download(repo))
PY

echo "== verify"
.venv/bin/python -c "import torch, lerobot, peft, libero, robosuite; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| lerobot', lerobot.__version__, '| peft', peft.__version__)"
.venv/bin/python -c "import torch; assert torch.version.cuda.startswith('12.6'), torch.version.cuda"
du -sh .venv
echo "== STEER INSTALL DONE. Next: sbatch tc1/02_smoke.sh"

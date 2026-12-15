#!/bin/bash
# Environment for Code-as-Steering: a copy of aspire/sim/.venv-libero (torch cu128, LIBERO-PRO, robosuite) plus lerobot + SmolVLA.
# Copying avoids re-downloading torch; the original venv is not touched.
set -e
cd "$(dirname "$0")"
export UV_HTTP_TIMEOUT=600
SIM_VENV="${SIM_VENV:-../sim/.venv-libero}"     # e.g. ~/ASPIRE/aspire/sim/.venv-libero from another checkout
[ -d .venv ] || cp -a "$SIM_VENV" .venv
uv pip install --python .venv/bin/python -c constraints.txt "lerobot[smolvla]==0.6.1" peft
.venv/bin/python -c "import torch, lerobot, libero; print(torch.__version__, torch.cuda.is_available(), lerobot.__version__)"

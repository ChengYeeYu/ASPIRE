#!/bin/bash
### Held-out tests, after all twelve sessions ###
# RUN=main sbatch tc1/05_heldout.sh      # unfinished after 6 h: submit it again
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=48G
#SBATCH --time=360
#SBATCH --signal=B:USR1@240
#SBATCH --job-name=abl-heldout
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source tc1/env.sh
: "${RUN:?}"
export_branch lib
run_python "$CODE/scripts/heldout.py" --run "$RUN"
"$PY" "$CODE/scripts/audit.py" --run "$RUN"
"$PY" "$CODE/scripts/report.py" --run "$RUN"

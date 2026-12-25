#!/bin/bash
### Frozen policy on all 40 tasks, 10 episodes each ###
# sbatch tc1/02_baselines.sh      # unfinished after 6 h: submit it again
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=48G
#SBATCH --time=360
#SBATCH --signal=B:USR1@240
#SBATCH --job-name=abl-baselines
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source tc1/env.sh
export_branch nolib
run_python "$CODE/scripts/baselines.py"
"$PY" "$CODE/scripts/pick_tasks.py" || true

#!/bin/bash
### Preflight: does everything work on a GPU node? Run this first ###
# cd ~/ASPIRE-steer/aspire/code_as_steering && mkdir -p logs && sbatch tc1/01_preflight.sh
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=48G
#SBATCH --time=60
#SBATCH --signal=B:USR1@240
#SBATCH --job-name=abl-preflight
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source tc1/env.sh
export JOB_END=$(( $(date +%s) + 55 * 60 ))
export_branch nolib; NOLIB="$CODE"
export_branch lib; LIB="$CODE"
hostname; nvidia-smi -L
run_python "$LIB/scripts/preflight.py" --lib "$LIB" --nolib "$NOLIB"

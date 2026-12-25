#!/bin/bash
### Merge the library arm's lessons after the three ablation tasks ###
# RUN=main sbatch tc1/04_merge.sh
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=48G
#SBATCH --time=75
#SBATCH --signal=B:USR1@240
#SBATCH --job-name=abl-merge
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source tc1/env.sh
export JOB_END=$(( $(date +%s) + 70 * 60 ))
: "${RUN:?}"
export_branch lib
run_python "$CODE/scripts/merge.py" --run "$RUN" --library "$CODE/library"

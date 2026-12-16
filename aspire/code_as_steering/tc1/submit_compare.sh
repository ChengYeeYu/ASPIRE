#!/bin/bash
# Queue the whole library-transfer comparison: prep -> seed arm -> library arm. Each job starts when the one before ends.
# Run on the head node from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && bash tc1/submit_compare.sh
# Other targets:                    TARGETS='libero_10_lan:6 ...' bash tc1/submit_compare.sh
# Targets chosen by the prep (gap):  TARGETS='' bash tc1/submit_compare.sh
set -euo pipefail
# Fixed targets, one per reserved suite. Each has no own paraphrase in the library (canon_devset.json) and is not a meta-test
# task (prompts/meta_split.md); the two object targets use different objects. TARGETS='' -> the prep's choice by the gap.
export TARGETS="${TARGETS-libero_10_lan:1 libero_object_lan:5 libero_object_swap:8}"
echo "targets: ${TARGETS:-(chosen by the prep)}"
mkdir -p logs
P=$(sbatch --parsable tc1/04_compare_prep.sh)
S=$(ARM=seed sbatch --parsable --dependency=afterok:"$P" tc1/05_compare_arm.sh)          # only after a successful prep
L=$(ARM=library sbatch --parsable --dependency=afterany:"$S" tc1/05_compare_arm.sh)      # after the seed arm, however it ends
echo "prep $P -> seed arm $S -> library arm $L"
echo "watch: squeue -u \$USER     cancel all: scancel $P $S $L"

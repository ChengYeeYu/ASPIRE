#!/bin/bash
# Queue the whole library-transfer comparison: prep -> seed arm -> library arm. Each job starts when the one before ends.
# Run on the head node from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && bash tc1/submit_compare.sh
# Own targets instead of the prep's choice:        TARGETS='libero_10_lan:1 ...' bash tc1/submit_compare.sh
set -euo pipefail
mkdir -p logs
P=$(sbatch --parsable tc1/04_compare_prep.sh)
S=$(ARM=seed sbatch --parsable --dependency=afterok:"$P" tc1/05_compare_arm.sh)          # only after a successful prep
L=$(ARM=library sbatch --parsable --dependency=afterany:"$S" tc1/05_compare_arm.sh)      # after the seed arm, however it ends
echo "prep $P -> seed arm $S -> library arm $L"
echo "watch: squeue -u \$USER     cancel all: scancel $P $S $L"

#!/bin/bash
# Queue the library-transfer comparison (option C: 2 tasks per perturbation type, in two groups of 3):
#   prep -> A seed -> A library -> B library -> B seed        (each job starts when the one before ends; B in reverse order)
# Run on the head node from the steer checkout:   cd ~/ASPIRE-steer/aspire/code_as_steering && bash tc1/submit_compare.sh
# If SLURM refuses a job (limit on queued jobs), the script stops and prints the command that queues the rest later:
#   FROM=<step> AFTER=<job id of the step before> bash tc1/submit_compare.sh
# Group targets: no own paraphrase in the library (canon_devset.json), no meta-test task (prompts/meta_split.md); objects 5 and 8
# swap roles between the groups (paraphrase in one, moved objects in the other).
set -euo pipefail
A_TARGETS="libero_10_lan:1 libero_object_lan:5 libero_object_swap:8"
B_TARGETS="libero_10_lan:6 libero_object_lan:8 libero_object_swap:5"
STEPS=(                                            # arm | name | targets | dependency on the step before
  "prep|||"
  "seed|mixedA|$A_TARGETS|afterok"
  "library|mixedA|$A_TARGETS|afterany"
  "library|mixedB|$B_TARGETS|afterany"
  "seed|mixedB|$B_TARGETS|afterany"
)
FROM="${FROM:-1}"
PREV="${AFTER:-}"
mkdir -p logs
for ((i = FROM; i <= ${#STEPS[@]}; i++)); do
  IFS='|' read -r arm name targets dep <<< "${STEPS[i - 1]}"
  dflag=()
  [ -n "$PREV" ] && dflag=(--dependency="${dep:-afterany}:$PREV")
  if [ "$arm" = prep ]; then
    label="prep (baselines of $A_TARGETS $B_TARGETS)"
    cmd=(env TARGETS="$A_TARGETS $B_TARGETS" sbatch --parsable ${dflag[@]+"${dflag[@]}"} tc1/04_compare_prep.sh)
  else
    label="$name $arm ($targets)"
    cmd=(env ARM="$arm" CMP_NAME="$name" TARGETS="$targets" sbatch --parsable ${dflag[@]+"${dflag[@]}"} tc1/05_compare_arm.sh)
  fi
  if id=$("${cmd[@]}" 2>&1); then
    echo "step $i: job $id  $label"
    PREV="$id"
  else
    echo "step $i NOT queued ($label): $id"
    echo "queue the rest later with:   FROM=$i AFTER=$PREV bash tc1/submit_compare.sh"
    exit 0
  fi
done
echo "all queued. watch: squeue -u \$USER    results: ~/steer_compare/mixedA/ and ~/steer_compare/mixedB/"

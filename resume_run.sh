#!/bin/bash
# Resume a previous ML-Master run from checkpoint
#
# Usage: ./resume_run.sh <experiment_name> [additional_steps]
#
# Examples:
#   ./resume_run.sh nomad2018-predict-transparent-conductors_20260213_202302
#   ./resume_run.sh nomad2018-predict-transparent-conductors_20260213_202302 30
#
# This will resume the run and continue for the specified number of additional steps
# (or the original step limit if not specified)

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <experiment_name> [additional_steps]"
    echo ""
    echo "Available checkpoints:"
    echo "----------------------"
    ls -lt ./logs/run/*/checkpoint.json 2>/dev/null | head -10 | while read line; do
        dir=$(echo "$line" | awk '{print $(NF)}' | xargs dirname | xargs basename)
        nodes=$(python3 -c "import json; f=open('./logs/run/${dir}/checkpoint.json'); d=json.load(f); print(len(d.get('nodes', [])))" 2>/dev/null || echo "?")
        echo "  - $dir (${nodes} nodes)"
    done
    exit 1
fi

RESUME_EXP_NAME="$1"
ADDITIONAL_STEPS="${2:-}"

# Check if checkpoint exists
if [ ! -f "./logs/run/${RESUME_EXP_NAME}/checkpoint.json" ]; then
    echo "ERROR: No checkpoint found for experiment: ${RESUME_EXP_NAME}"
    echo "Expected at: ./logs/run/${RESUME_EXP_NAME}/checkpoint.json"
    exit 1
fi

# Get current node count from checkpoint
CURRENT_NODES=$(python3 -c "import json; f=open('./logs/run/${RESUME_EXP_NAME}/checkpoint.json'); d=json.load(f); print(len(d.get('nodes', [])))" 2>/dev/null || echo "0")
echo "Checkpoint has ${CURRENT_NODES} nodes"

# Update run_nomad.sh to resume
export RESUME="true"
export RESUME_EXP_NAME

# Determine step limit
if [ -n "${ADDITIONAL_STEPS}" ]; then
    # Calculate new total = current + additional
    NEW_TOTAL=$((CURRENT_NODES + ADDITIONAL_STEPS))
    echo "Resuming with ${ADDITIONAL_STEPS} additional steps (total: ${NEW_TOTAL})"
    sed -i.bak "s/STEP_LIMIT=.*/STEP_LIMIT=${NEW_TOTAL}/" run_nomad.sh
fi

# Modify run_nomad.sh for resume
sed -i.bak 's/RESUME="false"/RESUME="true"/' run_nomad.sh
sed -i.bak "s/RESUME_EXP_NAME=\"\"/RESUME_EXP_NAME=\"${RESUME_EXP_NAME}\"/" run_nomad.sh

echo "=============================================="
echo "Resuming ML-Master run: ${RESUME_EXP_NAME}"
echo "Current progress: ${CURRENT_NODES} nodes"
echo "=============================================="

# Run
./run_nomad.sh

# Restore original values
sed -i.bak 's/RESUME="true"/RESUME="false"/' run_nomad.sh
sed -i.bak 's/RESUME_EXP_NAME=".*"/RESUME_EXP_NAME=""/' run_nomad.sh
rm -f run_nomad.sh.bak

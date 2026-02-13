#!/bin/bash
set -x # Print commands and their arguments as they are executed

# Dataset directory (same as run_nomad.sh)
dataset_dir="./mlebench_data"

# Check if data directory exists
if [ ! -d "${dataset_dir}" ]; then
    echo "ERROR: Data directory not found at ${dataset_dir}"
    echo "Please download the MLE-Bench data first."
    exit 1
fi

echo "Starting grading server..."
echo "Dataset directory: ${dataset_dir}"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Launch validation server (validates submission format)
# Note: This server is optional but recommended for checking submission validity
# Use simplified grading server (doesn't require mlebench package)
nohup python -u grading_server_simple.py \
  dataset_dir="${dataset_dir}" \
  data_dir="none" \
  desc_file="none" > grading_server.out 2>&1 &

echo "Grading server started in background (PID: $!)"
echo "Logs: grading_server.out"
echo ""
echo "To check if running: curl http://localhost:5001/health"
echo "To stop: pkill -f grading_server.py"



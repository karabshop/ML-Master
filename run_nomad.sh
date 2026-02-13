#!/bin/bash
set -x # Print commands and their arguments as they are executed

#############################################
# CONFIGURATION
#############################################

# Competition settings
EXP_ID=nomad2018-predict-transparent-conductors
AGENT_DIR=./

# Path to MLE-Bench data (stored locally in this repo)
dataset_dir="./mlebench_data"

# No GPU - CPU only
MEMORY_INDEX=""

#############################################
# SHOPIFY AI PROXY CONFIGURATION (Production)
# Using production proxy at https://proxy.shopify.ai
# Authentication via Okta SSO (auto-handled)
#############################################

# Production Shopify AI Proxy
PROXY_BASE_URL="https://proxy.shopify.ai/v1"
PROXY_API_KEY="shopify-eyJpZCI6IjVjYjY5Y2RkMTIyNTA4YzUyMjc2NDZlN2JjZjFiMWU2IiwibW9kZSI6InBlcnNvbmFsIiwiZW1haWwiOiJrYXJhYi5zemVAc2hvcGlmeS5jb20iLCJleHBpcnkiOjE3NzEwNzEzNjZ9-pZOPMVa8+PG0eAGGP7Lx7Sk962BCuyyPpSLn102ukCA="

# Code generation model (Gemini 3 Pro via Shopify proxy)
code_model=googlevertexai-global:gemini-3-pro-preview
code_temp=0.5
code_base_url="${PROXY_BASE_URL}"
code_api_key="${PROXY_API_KEY}"

# Feedback model (Gemini 3 Pro via Shopify proxy)
feedback_model=googlevertexai-global:gemini-3-pro-preview
feedback_temp=0.5
feedback_base_url="${PROXY_BASE_URL}"
feedback_api_key="${PROXY_API_KEY}"

#############################################
# RESOURCE ALLOCATION (8 cores, no GPU)
#############################################

start_cpu=0
CPUS_PER_TASK=8
end_cpu=$((start_cpu + CPUS_PER_TASK - 1))

# Time limit: 1 hour for testing (change to 43200 for full 12hr run)
TIME_LIMIT_SECS=3600

# Step limit: 20 for testing (change to 500 for full run)
STEP_LIMIT=20

# Reduce parallel search for CPU-only (default is 3)
# Using 1 to avoid process limit issues
PARALLEL_SEARCH=1

#############################################
# CHECKPOINT/RESUME SUPPORT
#############################################

# Set to "true" to resume from a previous run checkpoint
# When resuming, set RESUME_EXP_NAME to the exact experiment name to resume
RESUME="false"
RESUME_EXP_NAME=""  # e.g., "nomad2018-predict-transparent-conductors_20260213_202302"

#############################################
# RUN CONFIGURATION
#############################################

cd ${AGENT_DIR}

format_time() {
  local time_in_sec=$1
  local hours=$((time_in_sec / 3600))
  local minutes=$(((time_in_sec % 3600) / 60))
  local seconds=$((time_in_sec % 60))
  echo "${hours}hrs ${minutes}mins ${seconds}secs"
}
export TIME_LIMIT=$(format_time $TIME_LIMIT_SECS)
export STEP_LIMIT

mkdir -p ${AGENT_DIR}/logs

# Check if data exists
if [ ! -d "${dataset_dir}/${EXP_ID}/prepared/public" ]; then
    echo "=============================================="
    echo "ERROR: Data directory not found!"
    echo "Expected: ${dataset_dir}/${EXP_ID}/prepared/public"
    echo ""
    echo "Please download the NOMAD2018 data first."
    echo "See instructions in this script or README."
    echo "=============================================="
    exit 1
fi

# Check if instructions file exists
if [ ! -f "./dataset/full_instructions/${EXP_ID}/full_instructions.txt" ]; then
    echo "ERROR: Instructions file not found"
    echo "Expected at: ./dataset/full_instructions/${EXP_ID}/full_instructions.txt"
    exit 1
fi

# Check if Shopify production proxy is accessible
echo "Checking Shopify AI Proxy connectivity..."
if ! curl -s --max-time 10 "https://proxy.shopify.ai/health" > /dev/null 2>&1; then
    echo "=============================================="
    echo "WARNING: Cannot reach Shopify AI Proxy"
    echo "Make sure you're on the Shopify network or VPN"
    echo "=============================================="
fi

echo "=============================================="
echo "Starting ML-Master for ${EXP_ID}"
echo "Data directory: ${dataset_dir}/${EXP_ID}/prepared/public"
echo "Time limit: ${TIME_LIMIT}"
echo "Step limit: ${STEP_LIMIT}"
echo "CPUs: ${CPUS_PER_TASK}"
echo "Parallel searches: ${PARALLEL_SEARCH}"
echo "Code model: ${code_model}"
echo "=============================================="

#############################################
# LAUNCH ML-MASTER (CPU-only, no CUDA)
#############################################

# GPT models don't support steerable reasoning
STEERABLE_FLAG="agent.steerable_reasoning=false"

# Determine experiment name (new or resume)
if [ "${RESUME}" = "true" ] && [ -n "${RESUME_EXP_NAME}" ]; then
    EXP_NAME="${RESUME_EXP_NAME}"
    RESUME_FLAG="resume=true"
    echo "Resuming from checkpoint: ${EXP_NAME}"
else
    EXP_NAME="${EXP_ID}_$(date +%Y%m%d_%H%M%S)"
    RESUME_FLAG="resume=false"
    echo "Starting new run: ${EXP_NAME}"
fi

# Run without CUDA_VISIBLE_DEVICES since no GPU
# Note: taskset is Linux-only, skip on macOS
python3 main_mcts.py \
  dataset_dir="${dataset_dir}" \
  data_dir="${dataset_dir}/${EXP_ID}/prepared/public" \
  desc_file="./dataset/full_instructions/${EXP_ID}/full_instructions.txt" \
  exp_name="${EXP_NAME}" \
  start_cpu_id="${start_cpu}" \
  cpu_number="${CPUS_PER_TASK}" \
  agent.code.model="${code_model}" \
  agent.code.temp="${code_temp}" \
  agent.code.base_url="${code_base_url}" \
  agent.code.api_key="${code_api_key}" \
  agent.feedback.model="${feedback_model}" \
  agent.feedback.temp="${feedback_temp}" \
  agent.feedback.base_url="${feedback_base_url}" \
  agent.feedback.api_key="${feedback_api_key}" \
  agent.steps=${STEP_LIMIT} \
  agent.search.parallel_search_num=${PARALLEL_SEARCH} \
  exec.timeout=1800 \
  ${STEERABLE_FLAG} \
  ${RESUME_FLAG}

EXIT_CODE=$?
if [ $EXIT_CODE -eq 124 ]; then
  echo "Timed out after ${TIME_LIMIT}"
fi

echo "=============================================="
echo "Run complete!"
echo "Check logs/ and workspaces/ for results."
echo "=============================================="

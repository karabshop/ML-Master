#!/bin/bash
cd /Users/karabsze/src/github.com/Shopify/ML-Master
source .venv/bin/activate
exec python -u grading_server_simple.py dataset_dir=./mlebench_data

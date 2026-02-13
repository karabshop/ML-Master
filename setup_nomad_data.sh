#!/bin/bash
#
# Setup script for NOMAD2018 MLE-Bench data
#
# This script helps you download and prepare the NOMAD2018 competition data.
#

set -e

COMPETITION="nomad2018-predict-transparent-conductors"
DATA_DIR="./mlebench_data/${COMPETITION}"

echo "=============================================="
echo "NOMAD2018 Data Setup"
echo "=============================================="

# Check for kaggle credentials
if [ ! -f ~/.kaggle/kaggle.json ]; then
    echo ""
    echo "STEP 1: Set up Kaggle API credentials"
    echo "--------------------------------------"
    echo "You need Kaggle API credentials to download competition data."
    echo ""
    echo "1. Go to https://www.kaggle.com/settings"
    echo "2. Scroll to 'API' section"
    echo "3. Click 'Create New Token'"
    echo "4. This downloads kaggle.json"
    echo "5. Move it to ~/.kaggle/kaggle.json"
    echo ""
    echo "Commands:"
    echo "  mkdir -p ~/.kaggle"
    echo "  mv ~/Downloads/kaggle.json ~/.kaggle/"
    echo "  chmod 600 ~/.kaggle/kaggle.json"
    echo ""
    echo "After setting up credentials, run this script again."
    exit 1
fi

echo "Kaggle credentials found."

# Activate virtual environment if exists
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
fi

# Check kaggle CLI
if ! command -v kaggle &> /dev/null; then
    echo "Installing kaggle CLI..."
    pip install kaggle
fi

# Create directory structure
echo ""
echo "STEP 2: Creating directory structure"
echo "--------------------------------------"
mkdir -p "${DATA_DIR}/prepared/public"
mkdir -p "${DATA_DIR}/prepared/private"

# Download competition data
echo ""
echo "STEP 3: Downloading NOMAD2018 data from Kaggle"
echo "--------------------------------------"
echo "Note: You must accept competition rules at:"
echo "https://www.kaggle.com/c/${COMPETITION}/rules"
echo ""

cd "${DATA_DIR}/prepared/public"

# Download files
kaggle competitions download -c ${COMPETITION}

# Extract if zip file exists
if [ -f "${COMPETITION}.zip" ]; then
    echo "Extracting data..."
    unzip -o "${COMPETITION}.zip"
    rm "${COMPETITION}.zip"
fi

echo ""
echo "STEP 4: Preparing train/test split"
echo "--------------------------------------"

# For MLE-Bench, we need to create our own train/test split
# since we don't have access to the original test labels
# The original test.csv becomes our held-out test set
# We'll split the original train.csv for our local validation

# Check if files exist
if [ -f "train.csv" ] && [ -f "test.csv" ]; then
    echo "Data files found:"
    ls -la *.csv
    
    # Copy description.md if not exists
    if [ ! -f "description.md" ]; then
        echo "Creating description.md from competition instructions..."
        cat > description.md << 'EOF'
# NOMAD2018: Predict Transparent Conductors

Predict formation energy and bandgap energy for transparent conductor materials.

## Task
Predict two target properties:
- formation_energy_ev_natom
- bandgap_energy_ev

## Evaluation
Submissions are evaluated on the column-wise root mean squared logarithmic error (RMSLE).

## Submission Format
For each id in the test set, predict both formation_energy_ev_natom and bandgap_energy_ev:
```
id,formation_energy_ev_natom,bandgap_energy_ev
1,0.1779,1.8892
2,0.1779,1.8892
...
```
EOF
    fi
    
    echo ""
    echo "=============================================="
    echo "Setup complete!"
    echo "=============================================="
    echo ""
    echo "Data location: ${DATA_DIR}/prepared/public/"
    echo ""
    echo "Next steps:"
    echo "1. Start the grading server: bash launch_server.sh"
    echo "2. Run ML-Master: bash run_nomad.sh"
else
    echo "ERROR: Expected data files not found."
    echo "Please check the Kaggle download."
    ls -la
    exit 1
fi

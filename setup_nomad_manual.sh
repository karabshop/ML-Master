#!/bin/bash
# Manual setup script for NOMAD2018 data
# Use this if the Kaggle API key doesn't work

set -e

COMP="nomad2018-predict-transparent-conductors"
DATA_DIR="./mlebench_data/${COMP}"

echo "=========================================="
echo "Manual NOMAD2018 Data Setup"
echo "=========================================="
echo ""

# Check if data was downloaded to ~/Downloads
DOWNLOAD_ZIP="$HOME/Downloads/nomad2018-predict-transparent-conductors.zip"

if [ -f "$DOWNLOAD_ZIP" ]; then
    echo "Found downloaded zip at: $DOWNLOAD_ZIP"
    echo "Extracting..."
    
    mkdir -p "${DATA_DIR}/prepared/public"
    mkdir -p "${DATA_DIR}/prepared/private"
    
    # Extract to temporary location
    TEMP_DIR=$(mktemp -d)
    unzip -q "$DOWNLOAD_ZIP" -d "$TEMP_DIR"
    
    # Move files to correct locations
    mv "$TEMP_DIR"/*.csv "${DATA_DIR}/prepared/public/" 2>/dev/null || true
    mv "$TEMP_DIR"/train "${DATA_DIR}/prepared/public/" 2>/dev/null || true
    mv "$TEMP_DIR"/test "${DATA_DIR}/prepared/public/" 2>/dev/null || true
    
    # Clean up
    rm -rf "$TEMP_DIR"
    
    echo "Data extracted successfully!"
    echo ""
    echo "Files in ${DATA_DIR}/prepared/public/:"
    ls -la "${DATA_DIR}/prepared/public/"
else
    echo ""
    echo "STEP 1: Download the data manually"
    echo "-----------------------------------"
    echo "1. Go to: https://www.kaggle.com/c/nomad2018-predict-transparent-conductors/data"
    echo "2. Click 'Download All' button"
    echo "3. Save to ~/Downloads/"
    echo ""
    echo "STEP 2: Run this script again"
    echo "-----------------------------------"
    echo "After downloading, run: bash setup_nomad_manual.sh"
    echo ""
    exit 1
fi

# Check for description.md
DESC_FILE="${DATA_DIR}/description.md"
if [ ! -f "$DESC_FILE" ]; then
    echo ""
    echo "Creating description.md from competition page..."
    cat > "$DESC_FILE" << 'DESCRIPTION'
# NOMAD2018 - Predict Transparent Conductors

## Overview
Transparent conductors are critical components in many devices, from touchscreens to solar cells. The goal of this competition is to predict two key properties of transparent conductors using only their chemical formula and the properties of their constituent atoms.

## Target Variables
1. **bandgap** (eV) - The energy difference between the valence and conduction bands
2. **formation_energy** (eV/atom) - The thermodynamic stability of the material

## Evaluation Metric
Submissions are evaluated using **Root Mean Squared Logarithmic Error (RMSLE)**:

RMSLE = sqrt(1/n * sum((log(p_i + 1) - log(a_i + 1))^2))

Where:
- p_i is the predicted value
- a_i is the actual value
- n is the number of observations

The final score is the mean RMSLE across both targets.

## Data Files
- **train.csv** - Training data with id, formula, and target values (bandgap, formation_energy_per_atom)
- **test.csv** - Test data with id and formula
- **sample_submission.csv** - Submission format example
- **train/** - Directory with additional atomic structure data (geometry.xyz files)
- **test/** - Directory with additional atomic structure data for test set

## Submission Format
Submissions should have:
- id
- formation_energy_per_atom
- bandgap

Example:
```
id,formation_energy_per_atom,bandgap
1,0.1,1.5
2,0.2,2.0
```
DESCRIPTION
    echo "Created ${DESC_FILE}"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Start the grading server: bash launch_server.sh"
echo "2. Run ML-Master: bash run_nomad.sh"

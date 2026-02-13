"""
Simplified grading server for NOMAD2018 competition.
Validates submission format without requiring full mlebench package.
"""
import os
import sys
import pandas as pd
from pathlib import Path
from flask import Flask, jsonify, request

app = Flask(__name__)

# Get dataset_dir from command line args or environment
base_dir = "./mlebench_data"
for arg in sys.argv[1:]:
    if arg.startswith("dataset_dir="):
        base_dir = arg.split("=", 1)[1]
        break
base_dir = os.environ.get("DATASET_DIR", base_dir)

# Expected columns for NOMAD2018
EXPECTED_COLUMNS = {'id', 'formation_energy_per_atom', 'bandgap'}


def validate_nomad2018_submission(submission_path: Path, competition_id: str) -> tuple:
    """
    Validate submission format for NOMAD2018 competition.
    Returns (is_valid, message)
    """
    try:
        # Read submission
        df = pd.read_csv(submission_path)
        
        # Check columns
        actual_columns = set(df.columns)
        if actual_columns != EXPECTED_COLUMNS:
            missing = EXPECTED_COLUMNS - actual_columns
            extra = actual_columns - EXPECTED_COLUMNS
            msg = f"Column mismatch. Expected {EXPECTED_COLUMNS}. "
            if missing:
                msg += f"Missing: {missing}. "
            if extra:
                msg += f"Extra: {extra}."
            return False, msg
        
        # Check for NaN values
        if df.isnull().any().any():
            null_cols = df.columns[df.isnull().any()].tolist()
            return False, f"Submission contains NaN values in columns: {null_cols}"
        
        # Check that values are numeric and non-negative
        for col in ['formation_energy_per_atom', 'bandgap']:
            if not pd.api.types.is_numeric_dtype(df[col]):
                return False, f"Column '{col}' must be numeric"
            if (df[col] < 0).any():
                return False, f"Column '{col}' contains negative values (RMSLE requires non-negative)"
        
        # Load sample submission to check row count
        sample_path = Path(base_dir) / competition_id / "prepared" / "public" / "sample_submission.csv"
        if sample_path.exists():
            sample_df = pd.read_csv(sample_path)
            if len(df) != len(sample_df):
                return False, f"Row count mismatch: got {len(df)}, expected {len(sample_df)}"
            
            # Check IDs match
            if not set(df['id']) == set(sample_df['id']):
                return False, "ID values don't match expected submission IDs"
        
        return True, "Submission is valid"
        
    except pd.errors.EmptyDataError:
        return False, "Submission file is empty"
    except pd.errors.ParserError as e:
        return False, f"Failed to parse CSV: {str(e)}"
    except Exception as e:
        return False, f"Validation error: {str(e)}"


@app.route("/validate", methods=["POST"])
def validate():
    submission_file = request.files.get("file")
    if not submission_file:
        return jsonify({"error": "No file provided"}), 400
    
    competition_id = request.headers.get('exp-id')
    if not competition_id:
        return jsonify({"error": "Missing exp-id header"}), 400
    
    print(f"Validating submission for competition: {competition_id}")
    
    submission_path = Path("/tmp/submission_to_validate.csv")
    submission_file.save(submission_path)

    try:
        is_valid, result = validate_nomad2018_submission(submission_path, competition_id)
    except Exception as e:
        return jsonify({"error": "An unexpected error occurred.", "details": str(e)}), 500

    return jsonify({"result": result, "is_valid": is_valid})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "running"}), 200


if __name__ == "__main__":
    print(f"Starting simplified grading server...")
    print(f"Dataset directory: {base_dir}")
    app.run(host="0.0.0.0", port=5001)

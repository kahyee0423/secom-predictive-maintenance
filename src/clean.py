# In clean.py (Recommended Version)

import pandas as pd
import numpy as np
import os

RAW_DATA_PATH = "../data/raw/secom/"
PROCESSED_DATA_PATH = "../data/processed/"

def run_cleaning_standard():
    print("--- Starting Data Cleaning ---")
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

    raw_features_path = os.path.join(RAW_DATA_PATH, "secom.data")
    raw_labels_path = os.path.join(RAW_DATA_PATH, "secom_labels.data")
    
    try:
        X = pd.read_csv(raw_features_path, sep="\\s+", header=None)
        y = pd.read_csv(raw_labels_path, header=None).values.ravel()
    except FileNotFoundError:
        print(f"Error: Raw data files not found in '{RAW_DATA_PATH}'")
        return

    print(f"Original shape: X={X.shape}, y={y.shape}")

    print("\nImputing null values with column mean...")
    X = X.fillna(X.mean())
    print("Null value imputation complete. Any nulls left in X?", X.isnull().values.any())

    print(f"\nFound {X.duplicated().sum()} duplicate feature rows.")
    if X.duplicated().sum() > 0:
        duplicate_mask = X.duplicated(keep='first')

        X_cleaned = X[~duplicate_mask]
        y_series = pd.Series(y)
        y_cleaned = y_series[~duplicate_mask].values
        
        print("Duplicate rows removed.")
        print(f"Shape after duplicate removal: X={X_cleaned.shape}, y={y_cleaned.shape}")
    else:
        X_cleaned = X
        y_cleaned = y
        print("No duplicate rows to remove.")

    output_features_path = os.path.join(PROCESSED_DATA_PATH, "secom_cleaned.data")
    output_labels_path = os.path.join(PROCESSED_DATA_PATH, "secom_labels_cleaned.data")
    
    X_cleaned.to_csv(output_features_path, sep=" ", index=False, header=False)
    pd.DataFrame(y_cleaned).to_csv(output_labels_path, index=False, header=False)

    print(f"\nCleaning complete. Cleaned files saved to '{PROCESSED_DATA_PATH}'")

if __name__ == '__main__':
    run_cleaning_standard()
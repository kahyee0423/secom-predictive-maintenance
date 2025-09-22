import pandas as pd
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "secom")
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed")

def cleaning():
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

    # Show missing values
    print("\nNull values per column in X:")
    print(X.isnull().sum())

    print("\nNull values in y:", pd.Series(y).isnull().sum())

    # Impute missing values
    print("\nImputing null values with column mean...")
    X = X.fillna(X.mean())
    print("Null value imputation complete. Any nulls left in X?", X.isnull().values.any())

    # Check duplicates
    print("\nDuplicate rows in X:", X.duplicated().sum())
    print("\nDuplicate rows in y:", pd.Series(y).duplicated().sum())

    # Combine features and labels to drop exact duplicates
    df = X.copy()
    df['label'] = y

    # Drop rows with duplicate labels
    df = df.drop_duplicates(subset='label', keep='first')

    # Split back into X and y
    X = df.drop(columns='label')
    y = df['label'].values

    # Verify
    print("After removing duplicates: ")
    print("\nDuplicate rows in X:", X.duplicated().sum())
    print("Duplicate entries in y:", pd.Series(y).duplicated().sum())

    # Show class distribution instead of "duplicates in y"
    print("\nLabel distribution after cleaning:")
    print(pd.Series(y).value_counts())

    # Save cleaned data
    output_features_path = os.path.join(PROCESSED_DATA_PATH, "secom_cleaned.data")
    output_labels_path = os.path.join(PROCESSED_DATA_PATH, "secom_labels_cleaned.data")
    
    X.to_csv(output_features_path, sep=" ", index=False, header=False)
    pd.DataFrame(y).to_csv(output_labels_path, index=False, header=False)

    print(f"\nCleaning complete. Cleaned files saved to '{PROCESSED_DATA_PATH}'")

if __name__ == '__main__':
    cleaning()
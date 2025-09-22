import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_PATH = os.path.join(PROJECT_ROOT, "data", "models")

def load_raw_data():
    X = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "secom_cleaned.data"), sep="\\s+", header=None)
    y_raw = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "secom_labels_cleaned.data"), header=None)[0]
    
    y = y_raw.str.split().str[0].astype(int)
    print("Processed data loaded.")
    print("Class distribution:\n", y.value_counts())
    return X, y

def split_data(X, y):
    print("\nSplitting data...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=2/3, random_state=42, stratify=y_temp
    )
    print("Data splitting complete.")
    return X_train, y_train, X_val, y_val, X_test, y_test

def scale_features(X_train, X_val, X_test):
    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    os.makedirs(MODELS_PATH, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODELS_PATH, "minmax_scaler.pkl"))
    print("Scaling complete. Scaler saved.")
    return X_train_scaled, X_val_scaled, X_test_scaled

def select_features(X_train_scaled, y_train, X_val_scaled, X_test_scaled):
    forest = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    forest.fit(X_train_scaled, y_train)
    
    selector = SelectFromModel(forest, prefit=True, threshold="median")
    
    X_train_sel = selector.transform(X_train_scaled)
    X_val_sel = selector.transform(X_val_scaled)
    X_test_sel = selector.transform(X_test_scaled)
    
    selected_features = X_train_scaled.columns[selector.get_support()]
    
    X_train_final = pd.DataFrame(X_train_sel, columns=selected_features)
    X_val_final = pd.DataFrame(X_val_sel, columns=selected_features)
    X_test_final = pd.DataFrame(X_test_sel, columns=selected_features)
    
    joblib.dump(selector, os.path.join(MODELS_PATH, "feature_selector.pkl"))
    print(f"Feature selection complete. Reduced features from {X_train_scaled.shape[1]} to {X_train_final.shape[1]}. Selector saved.")
    return X_train_final, X_val_final, X_test_final

def remove_correlated_features(df, threshold=0.8):
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return to_drop

def process_and_save_data():
    X, y = load_raw_data()
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    X_train_scaled, X_val_scaled, X_test_scaled = scale_features(X_train, X_val, X_test)
    X_train_sel, X_val_sel, X_test_sel = select_features(X_train_scaled, y_train, X_val_scaled, X_test_scaled)

    dropped_cols = remove_correlated_features(X_train_sel, threshold=0.8)
    
    X_train_reduced = X_train_sel.drop(columns=dropped_cols)
    X_val_reduced = X_val_sel.drop(columns=dropped_cols)
    X_test_reduced = X_test_sel.drop(columns=dropped_cols)
    print(f"Dropped {len(dropped_cols)} features due to high correlation.")
    
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
    X_train_reduced.to_csv(os.path.join(PROCESSED_DATA_PATH, "x_train.csv"), index=False)
    X_val_reduced.to_csv(os.path.join(PROCESSED_DATA_PATH, "x_val.csv"), index=False)
    X_test_reduced.to_csv(os.path.join(PROCESSED_DATA_PATH, "x_test.csv"), index=False)
    
    y_train.to_csv(os.path.join(PROCESSED_DATA_PATH, "y_train.csv"), index=False)
    y_val.to_csv(os.path.join(PROCESSED_DATA_PATH, "y_val.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DATA_PATH, "y_test.csv"), index=False)
    
    print("\nPreprocessing complete. All files saved to:", PROCESSED_DATA_PATH)
    print("\nDataset Shapes")
    print(f"Training set:   {X_train_reduced.shape}, {y_train.shape}")
    print(f"Validation set: {X_val_reduced.shape}, {y_val.shape}")
    print(f"Test set:       {X_test_reduced.shape}, {y_test.shape}")
    
    return X_train_reduced, y_train, X_val_reduced, y_val, X_test_reduced, y_test

if __name__ == '__main__':
    process_and_save_data()
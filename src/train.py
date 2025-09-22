import numpy as np
import pandas as pd
import json
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical
from imblearn.over_sampling import SMOTE

PROCESSED_DATA_PATH = "../data/processed/"
MODELS_PATH = "../data/models/"
RESULTS_FILE = os.path.join(PROCESSED_DATA_PATH, "exp_results.json")
HISTORY_FILE = os.path.join(MODELS_PATH, "nn_history_off.json")

def log_results(file_path, name, report, best=False):
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": name,
        "test_report": report,
        "best_model": bool(best)
    }
    try:
        with open(file_path, "r") as f:
            results = json.load(f)
            if not isinstance(results, list):
                results = []
    except (FileNotFoundError, json.JSONDecodeError):
        results = []
    results.append(entry)
    with open(file_path, "w") as f:
        json.dump(results, f, indent=4)
    return entry

def mark_best_model(log_file, minority_class=1):
    try:
        with open(log_file, "r") as f:
            results = json.load(f)
            if not isinstance(results, list) or not results:
                return
    except (FileNotFoundError, json.JSONDecodeError):
        return
    
    f1_scores = [float(r["test_report"].get(str(minority_class), {}).get("f1-score", 0.0)) for r in results]
    if not f1_scores: return
    
    best_idx = int(np.argmax(f1_scores))
    for i, r in enumerate(results):
        r["best_model"] = (i == best_idx)
    
    with open(log_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nMarked '{results[best_idx]['model']}' as the best model in {log_file}")

def get_rf_model():
    return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

def get_xgb_model(y_train):
    num_majority = np.sum(y_train == 0)
    num_minority = np.sum(y_train == 1)
    
    return XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        n_jobs=-1, eval_metric="logloss"
    )

def get_nn_model(input_dim, num_classes):
    return Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu", kernel_regularizer=l2(0.001)),
        Dropout(0.3),
        Dense(32, activation="relu", kernel_regularizer=l2(0.001)),
        Dropout(0.2),
        Dense(num_classes, activation="softmax")
    ])

def evaluate_model(model, X_train, y_train, X_val, y_val, X_test, y_test,
                   name="Model", nn=False, save_path=None):
    history = None
    if nn:
        num_classes = len(np.unique(y_train))
        y_train_cat = to_categorical(y_train, num_classes)
        y_val_cat = to_categorical(y_val, num_classes)
        
        optimizer = Adam(learning_rate=0.0005)
        model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
        
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
        ]
        
        history = model.fit(
            X_train, y_train_cat, validation_data=(X_val, y_val_cat),
            epochs=50, batch_size=32, callbacks=callbacks, verbose=1
        )
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        if save_path: model.save(save_path)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        if save_path: joblib.dump(model, save_path)
    
    if save_path: print(f"{name} saved to {save_path}")
    
    report = classification_report(y_test, y_pred, output_dict=True, digits=4)
    print(f"\n--- Test Report for {name} ---\n")
    print(classification_report(y_test, y_pred, digits=4))
    
    return y_pred, report, history

def main():
    os.makedirs(MODELS_PATH, exist_ok=True)
    
    print("--- Loading Pre-processed Data ---")
    X_train = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "x_train.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "y_train.csv")).squeeze()
    X_val = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "x_val.csv"))
    y_val = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "y_val.csv")).squeeze()
    X_test = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "x_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "y_test.csv")).squeeze()
    print("Data loaded successfully.")

    print("\n--- Applying SMOTE to Training Data ---")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print("SMOTE applied.")

    print("\n--- Running RandomForest Experiment ---")
    rf_model = get_rf_model()
    _, report_rf, _ = evaluate_model(
        rf_model, X_train_res, y_train_res, X_val, y_val, X_test, y_test,
        name="RandomForest", save_path=os.path.join(MODELS_PATH, "rf_model.pkl")
    )
    log_results(RESULTS_FILE, "RandomForest", report_rf)

    print("\n--- Running XGBoost Experiment ---")
    y_train_xgb_res = np.where(y_train_res == -1, 0, 1)
    y_val_xgb = np.where(y_val == -1, 0, 1)
    y_test_xgb = np.where(y_test == -1, 0, 1)
    xgb_model = get_xgb_model(y_train_xgb_res)
    _, report_xgb, _ = evaluate_model(
        xgb_model, X_train_res, y_train_xgb_res, X_val, y_val_xgb, X_test, y_test_xgb,
        name="XGBoost", save_path=os.path.join(MODELS_PATH, "xgb_model.pkl")
    )
    log_results(RESULTS_FILE, "XGBoost", report_xgb)
    
    print("\n--- Running Neural Network Experiment ---")
    y_train_nn_res = np.where(y_train_res == -1, 0, 1)
    y_val_nn = np.where(y_val == -1, 0, 1)
    y_test_nn = np.where(y_test == -1, 0, 1)
    nn_model = get_nn_model(input_dim=X_train_res.shape[1], num_classes=2)
    _, report_nn, history_nn = evaluate_model(
        nn_model, X_train_res, y_train_nn_res, X_val, y_val_nn, X_test, y_test_nn,
        name="NeuralNetwork", nn=True, save_path=os.path.join(MODELS_PATH, "nn_model.keras")
    )
    log_results(RESULTS_FILE, "NeuralNetwork", report_nn)
    if history_nn:
        with open(HISTORY_FILE, "w") as f:
            json.dump(history_nn.history, f)
        print(f"Neural Network history saved to {HISTORY_FILE}")

    mark_best_model(RESULTS_FILE, minority_class=1)
    print("\n--- All experiments complete. ---")


if __name__ == '__main__':
    main()
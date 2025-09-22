import numpy as np
import pandas as pd
import json
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical
from imblearn.over_sampling import SMOTE

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_PATH = os.path.join(PROJECT_ROOT, "data", "models")
RESULTS_FILE = os.path.join(PROCESSED_DATA_PATH, "train_results.json")
HISTORY_FILE = os.path.join(MODELS_PATH, "nn_history.json")

def log_results(file_path, name, report, best_threshold=None,
                roc_auc=None, pr_auc=None, combined_score=None, best=False):
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": name,
        "test_report": report,
        "best_model": bool(best),
        "best_threshold": float(best_threshold) if best_threshold is not None else None,
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "pr_auc": float(pr_auc) if pr_auc is not None else None,
        "combined_score": float(combined_score) if combined_score is not None else None
    }
    def convert(o):
        if isinstance(o, (np.generic,)):
            return o.item()
        raise TypeError
    try:
        with open(file_path, "r") as f:
            results = json.load(f)
            if not isinstance(results, list):
                results = []
    except (FileNotFoundError, json.JSONDecodeError):
        results = []
    results.append(entry)
    with open(file_path, "w") as f:
        json.dump(results, f, indent=4, default=convert)
    return entry

def mark_best_model(log_file, minority_class=1, alpha=0.7, beta=0.3):
    try:
        with open(log_file, "r") as f:
            results = json.load(f)
            if not isinstance(results, list) or not results:
                return
    except (FileNotFoundError, json.JSONDecodeError):
        return
    scores = []
    for r in results:
        key = str(minority_class)
        report = r.get("test_report", {})
        f1 = float(report.get(key, {}).get("f1-score", 0.0))
        roc_auc = r.get("roc_auc", 0.0)
        score = alpha * f1 + beta * roc_auc
        r["combined_score"] = score
        scores.append(score)
    if not scores:
        return
    best_idx = int(np.argmax(scores))
    for i, r in enumerate(results):
        r["best_model"] = (i == best_idx)
    with open(log_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nMarked '{results[best_idx]['model']}' as the best model (Score={scores[best_idx]:.3f}) in {log_file}")

def get_rf_model(class_weight=None):
    return RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight
    )

def get_xgb_model(scale_pos_weight):
    return XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight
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

def tune_threshold(model, X_val, y_val, X_test, y_test, model_type="sklearn", name="Model"):
    """Finds best threshold (based on F1), evaluates on test set using that threshold and returns report + metrics."""
    if model_type == "sklearn":
        y_val_prob = model.predict_proba(X_val)[:, 1]
    elif model_type == "keras":
        y_val_prob = model.predict(X_val, verbose=0)[:, 1]
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    if model_type == "sklearn":
        y_test_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_test_prob = model.predict(X_test, verbose=0)[:, 1]
    y_test_pred = (y_test_prob >= best_threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_test_prob)
    pr_auc = average_precision_score(y_test, y_test_prob)
    report = classification_report(
        y_test, y_test_pred,
        labels=[0,1],
        target_names=["0","1"],
        output_dict=True,
        digits=4
    )

    print(f"\nBest threshold={best_threshold:.3f} "
          f"with F1={f1_scores[best_idx]:.3f}, "
          f"ROC-AUC={roc_auc:.3f}, PR-AUC={pr_auc:.3f}")
    print(f"--- Final Test Report for {name} ---\n")
    print(classification_report(y_test, y_test_pred, labels=[0,1], target_names=["0","1"], digits=4))

    return report, best_threshold, roc_auc, pr_auc

def evaluate_model(model, X_train, y_train, X_val, y_val, X_test, y_test,
                   name="Model", nn=False, save_path=None, class_weight=None):
    """Only trains & saves the model. Returns fitted model + history (for NN)."""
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
            X_train, y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=50, batch_size=32,
            callbacks=callbacks,
            verbose=1,
            class_weight=class_weight
        )
        if save_path:
            model.save(save_path)
    else:
        model.fit(X_train, y_train)
        if save_path:
            joblib.dump(model, save_path)

    if save_path:
        print(f"{name} saved to {save_path}")
    return model, history

def train():
    os.makedirs(MODELS_PATH, exist_ok=True)
    print("--- Loading Pre-processed Data ---")
    X_train = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "x_train.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "y_train.csv")).squeeze()
    X_val_final = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "x_val.csv"))
    y_val_final = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "y_val.csv")).squeeze()
    X_test = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "x_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "y_test.csv")).squeeze()
    print("Data loaded successfully.")

    y_train = np.where(y_train == -1, 0, 1)
    y_val_final = np.where(y_val_final == -1, 0, 1)
    y_test = np.where(y_test == -1, 0, 1)

    print("\n--- Applying SMOTE to Training Data (for RF + NN) ---")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print("SMOTE applied.")

    classes = np.unique(y_train_res)
    weights = compute_class_weight("balanced", classes=classes, y=y_train_res)
    class_weight_dict = dict(zip(classes, weights))
    print("Class Weights:", class_weight_dict)

    print("\n--- Running RandomForest Experiment ---")
    rf_model = get_rf_model(class_weight="balanced")
    rf_model, _ = evaluate_model(
    rf_model, X_train_res, y_train_res, X_val_final, y_val_final, X_test, y_test,
    name="RandomForest", save_path=os.path.join(MODELS_PATH, "rf_model.pkl")
    )
    report_rf, rf_best_threshold, rf_roc_auc, rf_pr_auc = tune_threshold(
        rf_model, X_val_final, y_val_final, X_test, y_test, "sklearn", name="RandomForest"
    )
    log_results(RESULTS_FILE, "RandomForest", report_rf, rf_best_threshold, rf_roc_auc, rf_pr_auc)

    print("\n--- Running XGBoost Experiment ---")
    neg, pos = np.bincount(y_train)
    scale_pos_weight = neg / pos
    xgb_model = get_xgb_model(scale_pos_weight)
    xgb_model, _ = evaluate_model(
        xgb_model, X_train_res, y_train_res, X_val_final, y_val_final, X_test, y_test,
        name="XGBoost", save_path=os.path.join(MODELS_PATH, "xgb_model.pkl")
    )
    report_xgb, th_xgb, auc_xgb, pr_xgb = tune_threshold(
        xgb_model, X_val_final, y_val_final, X_test, y_test, "sklearn", name="XGBoost"
    )
    log_results(RESULTS_FILE, "XGBoost", report_xgb, th_xgb, auc_xgb, pr_xgb)

    print("\n--- Running Neural Network Experiment ---")
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    nn_model = get_nn_model(input_dim, num_classes)
    nn_model, history = evaluate_model(
        nn_model, X_train_res, y_train_res, X_val_final, y_val_final, X_test, y_test,
        name="NeuralNetwork", nn=True, save_path=os.path.join(MODELS_PATH, "nn_model.keras")
    )
    report_nn, th_nn, auc_nn, pr_nn = tune_threshold(
        nn_model, X_val_final, y_val_final, X_test, y_test, "keras", name="NeuralNetwork"
    )
    log_results(RESULTS_FILE, "NeuralNetwork", report_nn, th_nn, auc_nn, pr_nn)

    if history:
        hist_file = os.path.join(MODELS_PATH, "nn_history.json")
        with open(hist_file, "w") as f:
            json.dump(history.history, f)
        print(f"Neural Network history saved to {hist_file}")

    mark_best_model(RESULTS_FILE, minority_class=1)
    print("\n--- All experiments complete. ---")

if __name__ == "__main__":
    train()
# SECOM Predictive Maintenance

This repository provides a full machine learning pipeline for predicting manufacturing failures using the **SECOM dataset**. It includes data cleaning, preprocessing, feature selection, modeling (RandomForest, XGBoost, Neural Network), evaluation, threshold tuning, and prediction.

---

## Overview

This project aims to predict failures in semiconductor manufacturing processes using machine learning models. The pipeline includes:

- **Data cleaning and preprocessing**
- **Feature scaling and selection**
- **Training multiple models**: RandomForest, XGBoost, and Neural Network
- **Threshold tuning** for optimal F1-score
- **Evaluation** using classification metrics, ROC-AUC, PR-AUC
- **Prediction** on new unseen data

The project is modular, so each step can be reused or replaced independently.

---

## Data

The project uses the **SECOM dataset**:

- **Features**: 590 sensor measurements  
- **Labels**: `1` = failure, `-1` = normal (converted to `1/0` internally)  
- **Challenge**:
  <b> **Imbalanced dataset** with fewer failure cases
  <b> **High dimensionality** with 590 sensor features
  <b> **Missing values** in several features
  <b> **Noisy sensor data**
  <b> **Highly correlated features**  
---

## Preprocessing Pipeline

### Cleaning (`clean.py`)

- Handle missing values (mean imputation)  
- Remove duplicate rows  
- Save cleaned features and labels to `data/processed/`  

### Scaling & Feature Selection (`preprocessing.py`)

- Split data: 70% train, 10% validation, 20% test  
- Scale features using `MinMaxScaler`  
- Select features using RandomForest (median threshold)  
- Remove highly correlated features (`threshold=0.8`)  
- Save processed datasets and preprocessing artifacts  

---

## Model Training (`train.py`)

Models trained:

- **RandomForest**  
- **XGBoost**  
- **Neural Network** (2 hidden layers, dropout, L2 regularization)  

Additional steps:

- Apply **SMOTE** to handle class imbalance  
- Compute **class weights** for balancing  
- Threshold tuning on validation set (F1-score optimization)  
- Save all models to `data/models/`  
- Log results to `data/processed/train_results.json`  

---

## Evaluation and Results

The models were evaluated using **precision, recall, F1-score, ROC-AUC, PR-AUC**:

| Model            | Best Threshold | ROC-AUC | PR-AUC | Combined Score | Best Model |
|------------------|----------------|---------|--------|----------------|------------|
| RandomForest     | 0.21           | 0.719   | 0.211  | 0.368          | False      |
| XGBoost          | 0.335          | 0.747   | 0.194  | 0.380          | True       |
| Neural Network   | 0.504          | 0.613   | 0.162  | 0.318          | False      |

- **XGBoost** is marked as the best model based on a weighted combination of F1-score (minority class) and ROC-AUC.  
- Minor class prediction remains challenging due to dataset imbalance.  

---

## Making Predictions (`predict.py`)

- Load the **best model** automatically  
- Apply saved **scaler** and **feature selector**  
- Make predictions on new input data (CSV format)  
- Output predictions as `PASS (0)` / `FAIL (1)`  
- Save results to `data/processed/predict_results.json`  

**Usage example:**

```bash
python src/predict.py path/to/new_data.csv


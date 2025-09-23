# SECOM Predictive Maintenance

This repository provides a full machine learning pipeline for predicting manufacturing failures using the **SECOM dataset**. It includes data cleaning, preprocessing, feature selection, modeling (RandomForest, XGBoost, Neural Network), evaluation, threshold tuning, and prediction.

---

## Table of Contents

- [Overview](#overview)
- [Data](#data)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Training](#model-training)
- [Evaluation and Results](#evaluation-and-results)
- [Weaknesses and Limitations](#weaknesses-and-limitations)
- [Making Predictions](#making-predictions)

---

## Overview

This project predicts failures in semiconductor manufacturing processes using machine learning. The pipeline is modular and covers:

- Data cleaning and preprocessing
- Feature scaling and selection
- Training models: RandomForest, XGBoost, Neural Network
- Threshold tuning for optimal F1-score
- Evaluation using classification metrics, ROC-AUC, PR-AUC
- Prediction on new unseen data

---

## Data

**SECOM dataset**:

- **Features**: 590 sensor measurements  
- **Labels**: `1` = failure, `-1` = normal (converted to `1/0` internally)  

**Key challenges**:

- Imbalanced dataset (fewer failure cases)
- High dimensionality
- Missing values
- Noisy and highly correlated features

---

## Preprocessing Pipeline

### Cleaning (`clean.py`)

- Handle missing values (mean imputation)  
- Remove duplicate rows  
- Save cleaned data to `data/processed/`  

### Scaling & Feature Selection (`preprocessing.py`)

- Split: 70% train, 10% validation, 20% test  
- Scale features with `MinMaxScaler`  
- Feature selection with RandomForest (median threshold)  
- Remove highly correlated features (`threshold=0.8`)  
- Save processed datasets and preprocessing artifacts  

---

## Model Training (`train.py`)

**Trained models**:

- RandomForest  
- XGBoost  
- Neural Network (2 hidden layers, dropout, L2 regularization)  

**Additional steps**:

- Apply **SMOTE** and compute class weights to address imbalance  
- Threshold tuning on validation set for F1-score  
- Save models to `data/models/`  
- Log results to `data/processed/train_results.json`  

---

## Evaluation and Results

**Metrics used**: Precision, Recall, F1-score, ROC-AUC, PR-AUC  

| Model            | Best Threshold | ROC-AUC | PR-AUC | Accuracy | Precision (1) | Recall (1) | F1-score (1) | Combined Score | Best Model |
|------------------|----------------|---------|--------|----------|---------------|------------|--------------|----------------|------------|
| RandomForest     | 0.21           | 0.719   | 0.211  | 0.766    | 0.141         | 0.476      | 0.217        | 0.368          | False      |
| XGBoost          | 0.335          | 0.747   | 0.194  | 0.886    | 0.208         | 0.238      | 0.222        | 0.380          | True       |
| Neural Network   | 0.504          | 0.613   | 0.162  | 0.864    | 0.161         | 0.238      | 0.192        | 0.318          | False      |

**Notes**:

- **Best Threshold**: Optimized on validation set for F1-score of the minority class  
- **Combined Score**: Weighted combination of minority class F1 (α=0.7) and ROC-AUC (β=0.3)  
- Minor class prediction remains challenging due to imbalance  
- **XGBoost** selected as best model based on combined score  

---

## Weaknesses and Limitations

**Data-related**:

- Class imbalance: Majority class dominates, metrics may be misleading  
- High dimensionality: Risk of overfitting, feature reduction may help  
- Missing values: Handling method may impact performance  

**Model Evaluation**:

- Reliance on overall metrics can hide minority class performance issues  
- ROC-AUC may be overly optimistic, PR-AUC preferred for imbalanced datasets  
- Single train-test split limits generalizability, cross-validation recommended  
- Neural network shows unstable validation performance, suggesting overfitting  

**Reporting**:

- Definition of “best model” and combined score could be more transparent  
- Environment warnings (version mismatch) may affect reproducibility  

**Recommendations**:

- Apply robust cross-validation  
- Use advanced feature selection or dimensionality reduction  
- Explore additional imbalance handling techniques  
- Clarify evaluation criteria for model selection  

---

## Making Predictions (`predict.py`)

- Load the **best model**  
- Apply saved **scaler** and **feature selector**  
- Predict on new CSV input  
- Output `PASS (0)` / `FAIL (1)`  
- Save results to `data/processed/predict_results.json`  

**Usage**:

```bash
python src/predict.py path/to/new_data.csv


# SECOM Predictive Maintenance

This repository provides a full machine learning pipeline for predicting manufacturing failures using the **SECOM dataset**. It includes data cleaning, preprocessing, feature selection, modeling (RandomForest, XGBoost, Neural Network), evaluation, threshold tuning and prediction.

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

## Table of Contents
- [Overview](#overview)
- [Data](#data)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Training](#model-training-trainpy)
- [Evaluation and Results](#evaluation-and-results)
- [Weaknesses of SECOM Dataset Analysis](#weaknesses-of-secom-dataset-analysis)
- [Making Predictions](#making-predictions-predictpy)

---

## Data

The project uses the **SECOM dataset**:

- **Features**: 590 sensor measurements  
- **Labels**: `1` = failure, `-1` = normal (converted to `1/0` internally)  
- **Challenge**:
  <br> 1. **Imbalanced dataset** with fewer failure cases
  <br> 2. **High dimensionality** with 590 sensor features
  <br> 3. **Missing values** in several features
  <br> 4. **Noisy sensor data**
  <br> 5. **Highly correlated features** 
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

The table below summarizes the evaluation metrics for all trained models on the SECOM dataset. It includes threshold tuning, ROC-AUC, PR-AUC, combined score, accuracy, and minority class (failure) metrics.

| Model            | Best Threshold | ROC-AUC | PR-AUC | Accuracy | Precision (1) | Recall (1) | F1-score (1) | Combined Score | Best Model |
|------------------|----------------|---------|--------|----------|---------------|------------|--------------|----------------|------------|
| RandomForest     | 0.21           | 0.719   | 0.211  | 0.766    | 0.141         | 0.476      | 0.217        | 0.368          | False      |
| XGBoost          | 0.335          | 0.747   | 0.194  | 0.886    | 0.208         | 0.238      | 0.222        | 0.380          | True       |
| Neural Network   | 0.504          | 0.613   | 0.162  | 0.864    | 0.161         | 0.238      | 0.192        | 0.318          | False      |

**Clarification:**
- **Best Threshold**: Optimized on validation set for F1-score of the minority class (failure = 1).  
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve.  
- **PR-AUC**: Area under the Precision-Recall curve, better reflects performance on imbalanced datasets.  
- **Combined Score**: Weighted combination of minority class F1 (α=0.7) and ROC-AUC (β=0.3).  
- **Minority Class Metrics (1)**: Precision, Recall, and F1 for failure class to highlight performance on rare events.  
- **Best Model**: Model with the highest combined score.  

- Conclusion: **XGBoost** is marked as the best model based on a weighted combination of F1-score (minority class) and ROC-AUC.  
- Minor class prediction remains challenging due to dataset imbalance.  

---

# Weaknesses of SECOM Dataset Analysis

This analysis provides a comparative evaluation of **RandomForest**, **XGBoost**, and **Neural Network** models for the SECOM dataset. However, there are several weaknesses that should be considered for future improvements.

---

## Data-related Weaknesses

- **Class Imbalance**  
  The SECOM dataset is highly imbalanced, with significantly more "pass" instances than "fail" instances.  
  - Standard accuracy can be misleading, as a model predicting only the majority class could appear highly accurate but would be practically useless.  
  - Metrics like precision, recall, and F1-score are provided, but the analysis does not specify any techniques to handle the imbalance, such as **SMOTE**, undersampling, or using **class weights** during model training.

- **High Dimensionality and Feature Redundancy**  
  - The dataset contains **590 sensor measurements**, which increases model complexity and the risk of overfitting.  
  - The analysis does not indicate whether **feature selection** or **dimensionality reduction** techniques (e.g., PCA) were applied to remove irrelevant or redundant features.

- **Missing Values**  
  - SECOM contains a significant amount of missing data.  
  - The notebook does not specify how missing values were handled (e.g., mean, median, or advanced imputation methods), which could significantly impact model performance.

---

## Model Evaluation Weaknesses

- **Reliance on Overall Metrics**  
  - The comparison focuses on overall accuracy, precision, recall, and F1-score.  
  - For imbalanced datasets, evaluating **minority class performance** (the "fail" instances) is crucial.  
  - Confusion matrices indicate that while models predict the majority class well, they struggle to correctly identify minority instances.

- **Misleading AUC-ROC**  
  - ROC-AUC scores can be overly optimistic due to class imbalance.  
  - High AUC may be achieved even with poor minority class performance because the large number of true negatives dominates the metric.  
  - **Precision-Recall (PR) curves** and **PR-AUC** are generally more informative for imbalanced classification tasks.

- **Lack of Cross-Validation**  
  - The analysis is based on a single train-test split.  
  - Without cross-validation, the stability and generalizability of results cannot be reliably assessed.

- **Neural Network Training Instability**  
  - Validation accuracy fluctuates significantly across epochs.  
  - Validation performance is sometimes much lower than training accuracy, suggesting potential overfitting or unstable training.

---

## Interpretation and Reporting Weaknesses

- **Insufficient Detail on "Best Model"**  
  - XGBoost is labeled as the "best_model" based on the highest combined score.  
  - There is no clear definition or justification of how the **combined_score** is calculated.  
  - Ideally, the choice of the "best" model should consider the business problem and relative costs of **false positives vs false negatives**.

- **Inconsistent Version Warning**  
  - Warning:  
    ```
    InconsistentVersionWarning: Trying to unpickle estimator DecisionTreeClassifier from version 1.7.1 when using version 1.5.1
    ```  
  - Suggests potential environment issues. While not directly impacting results, it raises concerns about reproducibility.

---

## Summary

While this notebook provides a preliminary comparison of different models, a more rigorous analysis should include:

- Explicit strategies to address SECOM dataset challenges (imbalance, high dimensionality, missing values).  
- Nuanced evaluation of **minority class performance**.  
- Greater transparency in methodology and reporting.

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

# app/streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
from src.predict import predict
from src.utils import load_model
from src.preprocessing import preprocess_data
from src.utils import load_secom_data

st.set_page_config(page_title="SECOM Predictive Maintenance", layout="wide")
st.title("🔧 SECOM Predictive Maintenance Predictor")

# Sidebar: select model
model_name = st.sidebar.selectbox(
    "Select model to use:",
    ("Best Saved Model", "RandomForest", "XGBoost", "NeuralNetwork")
)

# Load model
try:
    model = load_model(model_name=model_name if model_name != "Best Saved Model" else "best_model")
    st.sidebar.success(f"✅ Loaded {model_name}")
except Exception as e:
    st.sidebar.error(f"Failed to load model: {e}")
    st.stop()

# Load example data
X_raw, y_true = load_secom_data()  # For demo; replace with your own CSV if needed
st.sidebar.markdown(f"Dataset loaded with {X_raw.shape[0]} samples and {X_raw.shape[1]} features.")

# Option: select a row to predict
row_idx = st.number_input(
    "Select row index for prediction (0-based):",
    min_value=0,
    max_value=X_raw.shape[0]-1,
    value=0
)

st.write("### Selected Input Features")
st.dataframe(X_raw.iloc[[row_idx]])

# Make prediction
prediction = predict(model, X_raw.iloc[[row_idx]])
st.write("### Prediction Result")
st.success(f"Predicted class: {prediction[0]}")

# Optional: show all predictions on dataset
if st.checkbox("Predict all dataset"):
    all_preds = predict(model, X_raw)
    st.write("### All Predictions")
    st.dataframe(pd.DataFrame({"True Label": y_true, "Predicted": all_preds}))
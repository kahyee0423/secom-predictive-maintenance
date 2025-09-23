import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import json
import os
import argparse 

MODELS_PATH = "data/models/"
PROCESSED_DATA_PATH = "data/processed/"
RESULTS_FILE = os.path.join(PROCESSED_DATA_PATH, "train_results.json")
SCALER_PATH = os.path.join(MODELS_PATH, "minmax_scaler.pkl")
SELECTOR_PATH = os.path.join(MODELS_PATH, "feature_selector.pkl")
MASTER_COLS_PATH = os.path.join(PROCESSED_DATA_PATH, "x_train.csv")
PREDICTIONS_JSON = os.path.join(PROCESSED_DATA_PATH, "predict_results.json")

def find_best_model():
    try:
        with open(RESULTS_FILE, "r") as f:
            results = json.load(f)
    except FileNotFoundError:
        print(f"Error: Results file not found at {RESULTS_FILE}")
        return None, None
    except json.JSONDecodeError:
        print(f"Error: Results file {RESULTS_FILE} is not valid JSON.")
        return None, None

    # Handle both list-style and dict-style results
    best_model_info = None
    if isinstance(results, list):
        best_model_info = next((r for r in results if r.get("best_model")), None)
    elif isinstance(results, dict):
        model_name = results.get("best_model")
        if model_name:
            best_model_info = {"model": model_name}

    if not best_model_info:
        print("Error: No 'best_model' found in the results file. Please run training.")
        return None, None

    model_name = best_model_info["model"]

    if model_name == "NeuralNetwork":
        model_path = os.path.join(MODELS_PATH, "nn_model.keras")
    elif model_name == "XGBoost":
        model_path = os.path.join(MODELS_PATH, "xgb_model.pkl")
    elif model_name == "RandomForest":
        model_path = os.path.join(MODELS_PATH, "rf_model.pkl")
    else:
        print(f"Error: Unknown model name '{model_name}' found in results.")
        return None, None

    print(f"Identified best model: {model_name}")
    return model_name, model_path

def predict(input_data: pd.DataFrame):
    if not os.path.exists(SCALER_PATH) or not os.path.exists(SELECTOR_PATH):
        raise FileNotFoundError("Scaler or Selector not found. Please run the preprocessing pipeline first.")

    print("Loading preprocessing artifacts and model...")
    scaler = joblib.load(SCALER_PATH)
    selector = joblib.load(SELECTOR_PATH)
    master_cols = pd.read_csv(MASTER_COLS_PATH).columns.tolist()
    model_name, model_path = find_best_model()

    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Best model file not found at {model_path}")

    if model_name == "NeuralNetwork":
        model = tf.keras.models.load_model(model_path)
    else:
        model = joblib.load(model_path)
    print("Model loaded successfully.")

    print("Applying preprocessing to new data...")
    data_scaled = scaler.transform(input_data)
    original_cols = [i for i in range(input_data.shape[1])]
    data_scaled_df = pd.DataFrame(data_scaled, columns=original_cols)
    data_selected = selector.transform(data_scaled_df)
    selected_feature_names = [str(c) for c in data_scaled_df.columns[selector.get_support()]]
    data_selected_df = pd.DataFrame(data_selected, columns=selected_feature_names)
    data_final = data_selected_df[master_cols]
    print("Preprocessing complete.")

    print("Making predictions...")
    if model_name == "NeuralNetwork":
        predictions = np.argmax(model.predict(data_final, verbose=0), axis=1)
    else:
        predictions = model.predict(data_final)
    final_predictions = np.where(predictions == -1, 0, predictions)

    return final_predictions

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict manufacturing failures on new data.")
    parser.add_argument("input_csv", help="Path to the input CSV file containing raw sensor data.")
    args = parser.parse_args()

    try:
        new_data = pd.read_csv(args.input_csv)
        try:
            new_data.columns = new_data.columns.astype(str)
        except ValueError:
            new_data.columns = list(range(new_data.shape[1]))
        final_predictions = predict(new_data)

        print("\n--- Prediction Results ---")
        results_list = []
        for i, p in enumerate(final_predictions):
            result = "FAIL" if p == 1 else "PASS"
            print(f"Sample {i+1}: Prediction = {p} ({result})")
            results_list.append({
                "sample": i + 1,
                "prediction": int(p),
                "label": result
            })

        # Save predictions to JSON only
        os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
        with open(PREDICTIONS_JSON, "w") as f:
            json.dump(results_list, f, indent=4)

        print(f"\nSaved predictions to: {PREDICTIONS_JSON}")

    except FileNotFoundError as e:
        print(f"Error: A required file was not found. {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
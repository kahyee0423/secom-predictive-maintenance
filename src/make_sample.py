import pandas as pd
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw")

df = pd.read_csv(
    os.path.join(RAW_DATA_PATH, "secom", "secom.data"),
    sep=r"\s+",
    header=None
)

df.columns = df.columns.astype(str)
sample = df.sample(n=100, random_state=42)
output_path = os.path.join(RAW_DATA_PATH, "sample_input.csv")
sample.to_csv(output_path, index=False, header=True)

print(f"Saved {output_path} with shape: {sample.shape}")
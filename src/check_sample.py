import pandas as pd

df = pd.read_csv("data/raw/sample_input.csv")

print("Shape:", df.shape)
print("First 5 columns:", df.columns[:5].tolist())
print("Last 5 columns:", df.columns[-5:].tolist())
print(df.head(2))

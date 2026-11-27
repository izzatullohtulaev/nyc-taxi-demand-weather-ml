import pandas as pd

# Load your already-cleaned 577-row CSV file (adjust filename if needed)
df = pd.read_csv("../data/processed/nyc_taxi_weather_aug2026.csv")

print("Shape (rows, cols):", df.shape)
print("Columns:", df.columns.tolist())
print("Any missing values?", df.isnull().sum().sum())
print("Date range:", df["picked_hour"].min(), "to", df["picked_hour"].max())
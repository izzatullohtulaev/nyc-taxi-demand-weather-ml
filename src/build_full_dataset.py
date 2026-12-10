import calendar
import gc
from pathlib import Path
import pandas as pd
import requests

# --- CONFIGURATION (Path-Safe) ---
YEAR = 2025
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / f"nyc_taxi_weather_{YEAR}.csv"

print(f"Looking for parquet files in: {RAW_DIR}")
monthly_counts = []

for month in range(1, 13):
    month_str = f"{month:02d}"
    file_path = RAW_DIR / f"yellow_tripdata_{YEAR}-{month_str}.parquet"
    
    if not file_path.exists():
        found = [f.name for f in RAW_DIR.glob("*.parquet")] if RAW_DIR.exists() else []
        raise FileNotFoundError(
            f"Missing file: {file_path}\n"
            f"Parquet files currently in {RAW_DIR}: {found}"
        )
    
    # 1. Read ONLY pickup datetime to protect 8 GB RAM
    df_month = pd.read_parquet(file_path, columns=["tpep_pickup_datetime"])
    df_month["tpep_pickup_datetime"] = pd.to_datetime(df_month["tpep_pickup_datetime"])
    
    # 2. Filter out corrupted meter dates outside this specific month
    last_day = calendar.monthrange(YEAR, month)[1]
    start_ts = f"{YEAR}-{month_str}-01 00:00:00"
    end_ts = f"{YEAR}-{month_str}-{last_day:02d} 23:59:59"
    
    df_month = df_month[
        (df_month["tpep_pickup_datetime"] >= start_ts) &
        (df_month["tpep_pickup_datetime"] <= end_ts)
    ]
    
    # 3. Floor to the hour and count pickups
    df_month["picked_hour"] = df_month["tpep_pickup_datetime"].dt.floor("h")
    hourly_m = df_month.groupby("picked_hour").size().reset_index(name="pickup_count")
    monthly_counts.append(hourly_m)
    
    print(f"  Month {month_str}: {len(df_month):,} valid trips -> {len(hourly_m)} hours")
    
    # 4. Immediately free RAM before loading the next month
    del df_month
    gc.collect()

# Combine all 12 months and enforce a continuous 8,760-hour timeline
hourly_taxi = pd.concat(monthly_counts, ignore_index=True)
hourly_taxi = hourly_taxi.groupby("picked_hour", as_index=False)["pickup_count"].sum()

full_timeline = pd.date_range(
    start=f"{YEAR}-01-01 00:00:00",
    end=f"{YEAR}-12-31 23:00:00",
    freq="h"
)
hourly_taxi = (
    hourly_taxi.set_index("picked_hour")
    .reindex(full_timeline, fill_value=0)
    .rename_axis("picked_hour")
    .reset_index()
)
print(f"\nContinuous {YEAR} taxi timeline built: {len(hourly_taxi)} hours (Zero-pickup hours filled: {(hourly_taxi['pickup_count'] == 0).sum()})")

# --- STEP 2: FETCH FULL-YEAR WEATHER FROM OPEN-METEO ---
print(f"\nFetching {YEAR} hourly weather data from Open-Meteo API...")
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 40.7128,
    "longitude": -74.0060,
    "start_date": f"{YEAR}-01-01",
    "end_date": f"{YEAR}-12-31",
    "hourly": [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "weather_code"
    ],
    "timezone": "America/New_York"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()
df_weather = pd.DataFrame(response.json()["hourly"])
df_weather["time"] = pd.to_datetime(df_weather["time"])

# Handle DST duplicate hour in November cleanly
df_weather = df_weather.groupby("time", as_index=False).mean()

# --- STEP 3: MERGE & FEATURE ENGINEERING (ZERO LEAKAGE) ---
df = pd.merge(hourly_taxi, df_weather, left_on="picked_hour", right_on="time", how="inner")
df = df.drop(columns=["time"]).sort_values("picked_hour").reset_index(drop=True)

# Calendar features
df["hour"] = df["picked_hour"].dt.hour
df["day_of_week"] = df["picked_hour"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["month"] = df["picked_hour"].dt.month

# Demand lags
df["demand_lag_1"] = df["pickup_count"].shift(1)
df["demand_lag_2"] = df["pickup_count"].shift(2)
df["demand_lag_24"] = df["pickup_count"].shift(24)
df["demand_lag_168"] = df["pickup_count"].shift(168)

# 1-hour lagged weather features
weather_cols = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "weather_code"]
for col in weather_cols:
    df[f"{col}_lag_1"] = df[col].shift(1)

# Drop concurrent weather columns to strictly prevent data leakage
df = df.drop(columns=weather_cols)

# Drop first 168 boundary hours with NaNs
df_clean = df.dropna().reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df_clean.to_csv(OUTPUT_PATH, index=False)

print(f"\nSuccess! Final 12-month dataset shape: {df_clean.shape}")
print(f"Date range: {df_clean['picked_hour'].min()} to {df_clean['picked_hour'].max()}")
print(f"Missing values: {df_clean.isnull().sum().sum()}")
print(f"Saved to: {OUTPUT_PATH}")
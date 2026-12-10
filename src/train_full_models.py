from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# --- 1. LOAD MASTER 2025 DATASET ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nyc_taxi_weather_2025.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["picked_hour"] = pd.to_datetime(df["picked_hour"])
df = df.sort_values("picked_hour").reset_index(drop=True)

# --- 2. DEFINE FEATURE SETS (MODEL A vs. MODEL B) ---
features_A = [
    "hour", "day_of_week", "is_weekend", "month",
    "demand_lag_1", "demand_lag_2", "demand_lag_24", "demand_lag_168"
]

weather_features = [
    "temperature_2m_lag_1", "relative_humidity_2m_lag_1",
    "precipitation_lag_1", "wind_speed_10m_lag_1", "weather_code_lag_1"
]

features_B = features_A + weather_features
target = "pickup_count"

# --- 3. CHRONOLOGICAL 80/20 TRAIN-TEST SPLIT (NO SHUFFLING) ---
split_idx = int(len(df) * 0.80)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

print(f"Train period: {train_df['picked_hour'].min()} to {train_df['picked_hour'].max()} ({len(train_df)} rows)")
print(f"Test period:  {test_df['picked_hour'].min()} to {test_df['picked_hour'].max()} ({len(test_df)} rows)\n")

# --- 4. DEFINE MODELS ---
def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )
    }

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# --- 5. TRAIN & COMPARE MODEL A vs. MODEL B ---
results = []
predictions = test_df[["picked_hour", "pickup_count", "precipitation_lag_1", "temperature_2m_lag_1", "hour", "is_weekend"]].copy()

for name in get_models().keys():
    # Model A: Baseline (No Weather)
    model_A = get_models()[name]
    model_A.fit(train_df[features_A], train_df[target])
    pred_A = model_A.predict(test_df[features_A])
    mae_A, rmse_A, r2_A = evaluate(test_df[target], pred_A)

    # Model B: Weather-Augmented
    model_B = get_models()[name]
    model_B.fit(train_df[features_B], train_df[target])
    pred_B = model_B.predict(test_df[features_B])
    mae_B, rmse_B, r2_B = evaluate(test_df[target], pred_B)

    predictions[f"{name}_pred_A"] = pred_A
    predictions[f"{name}_pred_B"] = pred_B

    results.append({
        "Model": name,
        "MAE_A (No Weather)": round(mae_A, 2),
        "MAE_B (+ Weather)": round(mae_B, 2),
        "MAE_Diff (B - A)": round(mae_B - mae_A, 2),
        "RMSE_A": round(rmse_A, 2),
        "RMSE_B": round(rmse_B, 2),
        "R2_A": round(r2_A, 4),
        "R2_B": round(r2_B, 4),
    })

results_df = pd.DataFrame(results)
print("=== OVERALL TEST SET RESULTS (NEGATIVE MAE_Diff = WEATHER IMPROVED MODEL) ===")
print(results_df.to_string(index=False))

# --- 6. REGIME ANALYSIS: DRY vs. PRECIPITATION HOURS ---
wet_mask = predictions["precipitation_lag_1"] > 0
dry_mask = ~wet_mask

print(f"\n=== REGIME ANALYSIS: DRY ({dry_mask.sum()} hrs) vs. WET/PRECIPITATION ({wet_mask.sum()} hrs) ===")
for name in get_models().keys():
    mae_dry_A = mean_absolute_error(predictions.loc[dry_mask, "pickup_count"], predictions.loc[dry_mask, f"{name}_pred_A"])
    mae_dry_B = mean_absolute_error(predictions.loc[dry_mask, "pickup_count"], predictions.loc[dry_mask, f"{name}_pred_B"])
    mae_wet_A = mean_absolute_error(predictions.loc[wet_mask, "pickup_count"], predictions.loc[wet_mask, f"{name}_pred_A"])
    mae_wet_B = mean_absolute_error(predictions.loc[wet_mask, "pickup_count"], predictions.loc[wet_mask, f"{name}_pred_B"])
    print(f"{name:18s} | Dry MAE: {mae_dry_A:.1f} -> {mae_dry_B:.1f} ({mae_dry_B - mae_dry_A:+.1f}) | Wet MAE: {mae_wet_A:.1f} -> {mae_wet_B:.1f} ({mae_wet_B - mae_wet_A:+.1f})")

results_df.to_csv(RESULTS_DIR / "full_2025_model_comparison.csv", index=False)
predictions.to_csv(RESULTS_DIR / "full_2025_test_predictions.csv", index=False)
print(f"\nSaved results and predictions to {RESULTS_DIR}")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

# --- 1. LOAD DATA & SAVED STAGE 6 PREDICTIONS ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "nyc_taxi_weather_2025.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

df = pd.read_csv(DATA_PATH)
df["picked_hour"] = pd.to_datetime(df["picked_hour"])
df = df.sort_values("picked_hour").reset_index(drop=True)

preds_df = pd.read_csv(RESULTS_DIR / "full_2025_test_predictions.csv")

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

# --- 2. PAIRED BOOTSTRAP & WILCOXON SIGNIFICANCE TEST (TEST SET) ---
print("=== 1. STATISTICAL SIGNIFICANCE ON OCT-DEC TEST SET (n = 1,719) ===")
rng = np.random.default_rng(42)
y_true = preds_df["pickup_count"].values

sig_rows = []
for name in ["Linear Regression", "Random Forest", "XGBoost"]:
    err_A = np.abs(y_true - preds_df[f"{name}_pred_A"].values)
    err_B = np.abs(y_true - preds_df[f"{name}_pred_B"].values)
    diff = err_B - err_A  # Positive = Model B has higher error (worse)

    # Paired bootstrap (10,000 resamples) for 95% CI of MAE difference
    boot_diffs = [
        np.mean(diff[rng.integers(0, len(diff), size=len(diff))])
        for _ in range(10_000)
    ]
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    _, p_wilcoxon = stats.wilcoxon(err_B, err_A)

    sig_rows.append({
        "Model": name,
        "Mean_Diff (B - A)": round(np.mean(diff), 2),
        "95%_CI_Low": round(ci_low, 2),
        "95%_CI_High": round(ci_high, 2),
        "Wilcoxon_p_value": f"{p_wilcoxon:.4e}"
    })

sig_df = pd.DataFrame(sig_rows)
print(sig_df.to_string(index=False))

# --- 3. 5-FOLD EXPANDING-WINDOW TIME-SERIES CROSS-VALIDATION ---
print("\n=== 2. 5-FOLD TIME-SERIES CROSS-VALIDATION (XGBOOST) ===")
tscv = TimeSeriesSplit(n_splits=5)
cv_rows = []

for fold, (train_idx, val_idx) in enumerate(tscv.split(df), start=1):
    tr, va = df.iloc[train_idx], df.iloc[val_idx]

    mA = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    mB = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)

    mA.fit(tr[features_A], tr[target])
    mB.fit(tr[features_B], tr[target])

    mae_A = mean_absolute_error(va[target], mA.predict(va[features_A]))
    mae_B = mean_absolute_error(va[target], mB.predict(va[features_B]))

    cv_rows.append({
        "Fold": fold,
        "Val_Start": str(va["picked_hour"].min())[:10],
        "Val_End": str(va["picked_hour"].max())[:10],
        "MAE_A": round(mae_A, 2),
        "MAE_B": round(mae_B, 2),
        "Diff (B - A)": round(mae_B - mae_A, 2)
    })

cv_df = pd.DataFrame(cv_rows)
print(cv_df.to_string(index=False))

# --- 4. FEATURE IMPORTANCE & 24-HOUR HORIZON ABLATION ---
split_idx = int(len(df) * 0.80)
train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

xgb_B = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
xgb_B.fit(train_df[features_B], train_df[target])

imp_df = pd.DataFrame({
    "Feature": features_B,
    "Gain_Importance": np.round(xgb_B.feature_importances_, 4)
}).sort_values("Gain_Importance", ascending=False)

print("\n=== 3. XGBOOST MODEL B FEATURE IMPORTANCE ===")
print(imp_df.to_string(index=False))

# 24-hour ahead ablation (removing demand_lag_1 and demand_lag_2)
features_A_24h = ["hour", "day_of_week", "is_weekend", "month", "demand_lag_24", "demand_lag_168"]
features_B_24h = features_A_24h + weather_features

mA_24 = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
mB_24 = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)

mA_24.fit(train_df[features_A_24h], train_df[target])
mB_24.fit(train_df[features_B_24h], train_df[target])

mae_A_24 = mean_absolute_error(test_df[target], mA_24.predict(test_df[features_A_24h]))
mae_B_24 = mean_absolute_error(test_df[target], mB_24.predict(test_df[features_B_24h]))

print("\n=== 4. 24-HOUR AHEAD ABLATION (WITHOUT DEMAND_LAG_1 & LAG_2) ===")
print(f"XGBoost 24h-Ahead | MAE_A: {mae_A_24:.2f} -> MAE_B: {mae_B_24:.2f} (Diff: {mae_B_24 - mae_A_24:+.2f})")

sig_df.to_csv(RESULTS_DIR / "significance_tests.csv", index=False)
cv_df.to_csv(RESULTS_DIR / "timeseries_cv.csv", index=False)
imp_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
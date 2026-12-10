from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

comp_df = pd.read_csv(RESULTS_DIR / "full_2025_model_comparison.csv")
cv_df = pd.read_csv(RESULTS_DIR / "timeseries_cv.csv")
imp_df = pd.read_csv(RESULTS_DIR / "feature_importance.csv").head(10).iloc[::-1]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

# --- Panel A: Test Set MAE Comparison ---
x = np.arange(len(comp_df))
w = 0.36
axes[0].bar(x - w/2, comp_df["MAE_A (No Weather)"], width=w, label="Model A (No Weather)", color="#2b5c8f")
axes[0].bar(x + w/2, comp_df["MAE_B (+ Weather)"], width=w, label="Model B (+ Weather)", color="#d95f02")
axes[0].set_xticks(x)
axes[0].set_xticklabels(["Linear\nRegression", "Random\nForest", "XGBoost"])
axes[0].set_ylabel("Test MAE (Pickups / Hour)")
axes[0].set_title("A. Oct–Dec 2025 Test Error")
axes[0].legend(frameon=False)
axes[0].grid(axis="y", alpha=0.25)

# --- Panel B: 5-Fold Time-Series CV ---
folds = [f"Fold {f}\n({s[5:]} to {e[5:]})" for f, s, e in zip(cv_df["Fold"], cv_df["Val_Start"], cv_df["Val_End"])]
axes[1].plot(folds, cv_df["MAE_A"], marker="o", linewidth=2, label="Model A (No Weather)", color="#2b5c8f")
axes[1].plot(folds, cv_df["MAE_B"], marker="s", linewidth=2, linestyle="--", label="Model B (+ Weather)", color="#d95f02")
axes[1].set_ylabel("Validation MAE (Pickups / Hour)")
axes[1].set_title("B. 5-Fold Expanding-Window CV (XGBoost)")
axes[1].tick_params(axis="x", labelsize=8)
axes[1].legend(frameon=False)
axes[1].grid(axis="y", alpha=0.25)

# --- Panel C: Top 10 Feature Importances ---
weather_cols = {"precipitation_lag_1", "temperature_2m_lag_1", "wind_speed_10m_lag_1", "weather_code_lag_1", "relative_humidity_2m_lag_1"}
colors = ["#d95f02" if f in weather_cols else "#2b5c8f" for f in imp_df["Feature"]]
axes[2].barh(imp_df["Feature"], imp_df["Gain_Importance"], color=colors)
axes[2].set_xlabel("XGBoost Gain Importance")
axes[2].set_title("C. Top 10 Features (Blue: Lag/Time, Orange: Weather)")
axes[2].grid(axis="x", alpha=0.25)

plt.tight_layout()
out_path = RESULTS_DIR / "paper_main_results.png"
plt.savefig(out_path, bbox_inches="tight")
print(f"Saved publication figure to {out_path}")
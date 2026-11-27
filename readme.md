# Does Weather Information Improve Short-Term Taxi Demand Prediction?
### A Comparative Machine Learning Study Using NYC Taxi Data

---

## 📌 Research Overview
* **Main Research Question:** Does adding historical weather observations improve the accuracy of one-hour-ahead NYC Yellow Taxi demand predictions?
* **Hypothesis:** Weather features (especially precipitation and extreme temperatures) may improve short-term demand forecasting during unusual weather conditions, though their overall impact across normal hours may be modest.
* **Methodological Safeguard (Anti-Leakage):** To predict demand at hour $t$, models only use information strictly available prior to hour $t$ (e.g., 1-hour lagged weather observations and past taxi demand lags). Concurrent weather data from hour $t$ is never used.

---

## 🚦 Project Progress & Roadmap

### ✅ Stage 1: Research Design & Setup *(Completed)*
- [x] Defined research question, hypothesis, and evaluation metrics (`MAE`, `RMSE`, $R^2$).
- [x] Established project directory structure (`data/raw`, `data/processed`, `src`, `notebooks`, `figures`, `results`).
- [x] Designed anti-leakage lag strategy (1-hour shifted weather features).

### ✅ Stage 2: Data Collection & Preprocessing *(Completed — Prototype Scale)*
- [x] Inspected raw NYC TLC Yellow Taxi Parquet data (3.3M+ monthly records) and resolved timestamp anomalies.
- [x] Aggregated raw pickups into exact hourly counts (`744` hours for August 2026).
- [x] Retrieved matching hourly weather data (`temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `weather_code`) via the Open-Meteo Historical API (`America/New_York` timezone).
- [x] Engineered calendar features (`hour`, `day_of_week`, `is_weekend`), demand lags (`1h`, `2h`, `24h`, `168h`), and 1-hour weather lags.
- [x] Exported clean, leakage-free prototype dataset (`577` rows) to `data/processed/`.

### 🔄 Stage 3: Exploratory Data Analysis (EDA) & Sanity Checks *(Current Stage)*
- [ ] Verify final processed CSV columns and confirm zero missing values or concurrent weather leakage.
- [ ] Visualize hourly taxi demand cycles (rush hours vs. overnight lows, weekdays vs. weekends).
- [ ] Analyze demand distributions during rainy hours (`precipitation_lag_1 > 0`) vs. dry hours.

### ⏳ Stage 4: Prototype Modeling (Model A vs. Model B) *(Upcoming)*
- [ ] Perform chronological Train/Test split (no random shuffling).
- [ ] Train **Model A (Baseline — No Weather)** using only calendar and historical demand lag features.
- [ ] Train **Model B (Weather-Augmented)** adding 1-hour lagged weather features.
- [ ] Compare **Linear Regression**, **Random Forest**, and **XGBoost** across `MAE`, `RMSE`, and $R^2$.

### ⏳ Stage 5: Data Scaling (Multi-Month Dataset) *(Upcoming)*
- [ ] Scale the verified preprocessing pipeline from 1 month (August prototype) to **6–12 full months** of NYC TLC and Open-Meteo data to capture seasonal weather variation (summer heat vs. winter snow/rain).

### ⏳ Stage 6: Error & Regime Analysis *(Upcoming)*
- [ ] Evaluate model performance across specific conditions:
  - Rainy vs. dry hours
  - Rush hours vs. non-rush hours
  - Weekdays vs. weekends
- [ ] Extract feature importance scores to identify which weather variables contribute most.

### ⏳ Stage 7: Paper Writing & Reproducibility *(Upcoming)*
- [ ] Document methodology, limitations (Yellow Taxi scope, 1-hour lag vs. live forecasts), and statistical comparisons.
- [ ] Finalize clean scripts, figures, and repository documentation for peer review.

---

## 📂 Project Structure

```text
TaxiDemandPredictionByWeather/
├── data/
│   ├── raw/            # Raw NYC TLC Parquet files (not tracked in Git)
│   └── processed/      # Cleaned hourly merged CSV datasets
├── notebooks/          # Jupyter notebooks for EDA and experiments
├── src/                # Reusable Python scripts for data prep and modeling
├── figures/            # Generated plots for analysis and paper
├── results/            # Model evaluation metrics and comparison tables
└── README.md           # Project overview and progress tracker
```

---

## 🛠️ Tech Stack & Data Sources
* **Language & Libraries:** Python, Pandas, NumPy, Matplotlib, Requests, Scikit-learn, XGBoost
* **Taxi Data:** [NYC Taxi & Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
* **Weather Data:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (`40.7128° N, -74.0060° W`)
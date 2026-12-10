import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

df = pd.read_csv("nyc_taxi_weather_aug2026.csv")

# We are going to predict the pickup_count
target = "pickup_count"

# At this point, we want to see whether the weather data effects the demand prediction.
# That's why, we're splitting the feature to 2 sections: one with only the time and the demand in previous hour, previous hour and previous week; and one with what was the weather like in the previous times



# define the Feature Set A (calendar + past demand)
features_A = ['hour', 'day_of_week', 'is_weekend', 'demand_lag_1', 'demand_lag_2', 'demand_lag_24', 'demand_lag_168']

# define the feature set B (weather + set A)
weather_features = ["temperature_2m_lag_1", "relative_humidity_2m_lag_1", "precipitation_lag_1", "wind_speed_10m_lag_1", "weather_code_lag_1"]
features_B = features_A + weather_features

# Train/test split - 80/20 chronological order
split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

# # Print the overview of what sections we want to train and test our model
# print(f"Total rows: {len(df)}")
# print(f"Train rows: {len(train_df)} ({train_df['picked_hour'].min()} to {train_df['picked_hour'].max()})")
# print(f"Test rows:  {len(test_df)} ({test_df['picked_hour'].min()} to {test_df['picked_hour'].max()})")

x_train_A = train_df[features_A]
y_train = train_df[target]
x_test_A = test_df[features_A]
y_test = test_df[target]

x_train_B = train_df[features_B]
x_test_B = test_df[features_B]

# TRAIN/TEST MODEL A(without weather)
model_A = LinearRegression()
model_A.fit(x_train_A, y_train) # Model A studies the first 460 hours
preds_A = model_A.predict(x_test_A)

# TRAIN/TEST MODEL B(with weather)
model_B = LinearRegression()
model_B.fit(x_train_B, y_train) # model B studies the first 460 hours WITH WEATHER
preds_B = model_B.predict(x_test_B) # model B takes a pop quiz from the 116 hours

# Comparing scores
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:28s} | MAE: {mae:6.1f} | RMSE: {rmse:6.1f} | R²: {r2:.4f}")

print("===LINEAR REGRESSION RESULTS (prototype)===")
evaluate("Model A(no weather)", y_test, preds_A)
evaluate("Model B(with weather)", y_test, preds_B)

# --- 2. RANDOM FOREST ---
rf_A = RandomForestRegressor(n_estimators=100, random_state=42)
rf_A.fit(x_train_A, y_train)
rf_preds_A = rf_A.predict(x_test_A)

rf_B = RandomForestRegressor(n_estimators=100, random_state=42)
rf_B.fit(x_train_B, y_train)
rf_preds_B = rf_B.predict(x_test_B)

print("\n=== RANDOM FOREST RESULTS (TEST SET) ===")
evaluate("Model A (No Weather)", y_test, rf_preds_A)
evaluate("Model B (With Weather)", y_test, rf_preds_B)

# --- 3. XGBOOST ---
xgb_A = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
xgb_A.fit(x_train_A, y_train)
xgb_preds_A = xgb_A.predict(x_test_A)

xgb_B = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
xgb_B.fit(x_train_B, y_train)
xgb_preds_B = xgb_B.predict(x_test_B)

print("\n=== XGBOOST RESULTS (TEST SET) ===")
evaluate("Model A (No Weather)", y_test, xgb_preds_A)
evaluate("Model B (With Weather)", y_test, xgb_preds_B)


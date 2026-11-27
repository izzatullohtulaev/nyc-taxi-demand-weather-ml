import pandas as pd
import requests

df_taxi = pd.read_parquet('data/raw/august-data.parquet', columns=['tpep_pickup_datetime'], engine="fastparquet")

df_taxi['tpep_pickup_datetime'] = pd.to_datetime(df_taxi['tpep_pickup_datetime'])

target_start = "2026-08-01 00:00:00"
target_end = "2026-08-31 23:59:59"
df_taxi = df_taxi[
    (df_taxi['tpep_pickup_datetime'] >= target_start) &
    (df_taxi['tpep_pickup_datetime'] <= target_end)
]

df_taxi['picked_hour'] = df_taxi['tpep_pickup_datetime'].dt.floor('h')
hourly_demand = df_taxi.groupby('picked_hour').size().reset_index(name="pickup_count")

# print("Hourly demand summary:")
# print(hourly_demand.head())
# print("Average demand per hour:", round(hourly_demand['pickup_count'].mean()))
# print("Total hours recorded: ", len(hourly_demand))

# print(df_taxi[40:70].to_string())

# -----STEP 2(weather)-----
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 40.7128,
    "longitude": -74.0060,
    "start_date": "2026-08-01",
    "end_date": "2026-08-31",
    "hourly": ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "weather_code"],
    "timezone": "America/New_York"
}

response = requests.get(url, params=params)
weather_json = response.json()

df_weather = pd.DataFrame(weather_json['hourly'])
df_weather['time'] = pd.to_datetime(df_weather['time'])

# print("\nHourly Weather data summary: ")
# print(df_weather.head().to_string())

#-----STEP 3(merging)---
df = pd.merge(hourly_demand, df_weather, left_on="picked_hour", right_on="time", how="inner")
df = df.drop(columns="time")
df = df.sort_values('picked_hour').reset_index(drop=True)

# print(df.sample(3).to_string())

#-----STEP 4(creating calendar columns)----
df['hour'] = df['picked_hour'].dt.hour
df['day_of_week'] = df['picked_hour'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x>=5 else 0)

#---taxi demand lags---
df['demand_lag_1'] = df['pickup_count'].shift(1) #1 hour lag
df['demand_lag_2'] = df['pickup_count'].shift(2) #2 hour lag
df['demand_lag_24'] = df['pickup_count'].shift(24) #same hour yesterday
df['demand_lag_168'] = df['pickup_count'].shift(168) #same hour last week

#---weather lags----
weather_cols = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "weather_code"]
for col in weather_cols:
    df[f"{col}_lag_1"] = df[f"{col}"].shift(1)
    
# removing original weather-related columns
df = df.drop(columns=weather_cols)

#showing the difference before dropping the rows that include empty cells
# print(f"Dataset shape before dropping the empty values: {df.shape}")
# df_clean = df.dropna().reset_index(drop=True)
# print(f"Dataset shape after dropping: {df_clean.shape}")

#saving the final file
# output_path = "data/processed/nyc_taxi_weather_aug2026.csv"
# # df_clean.to_csv(output_path, index=False)
# print(f"Saved!\nFirst 3 rows:\n{df_clean.head(3)}")


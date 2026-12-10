import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("processed/nyc_taxi_weather_aug2026.csv")

# Separate dry and rainy hours
dry_hours = df[df['precipitation_lag_1'] == 0]
rainy_hours = df[df['precipitation_lag_1'] > 0]

# # Show statistics for both types of hours
# print(f"Number of dry hours: {len(dry_hours)}. Average mean demand: {dry_hours['pickup_count'].mean()}")
# print('____________________________')
# print(f"Number of rainy hours: {len(rainy_hours)}. Average mean demand: {rainy_hours['pickup_count'].mean()}")

# Making a 2-panel plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Assigning infos to panel A (Average taxi demand by hour - Weekday vs. Weekend)
hourly_profile = df.groupby(["hour", "is_weekend"])["pickup_count"].mean().unstack()
axes[0].plot(hourly_profile.index, hourly_profile[0], marker='o', label="Weekdays(Mon-Fri)")
axes[0].plot(hourly_profile.index, hourly_profile[1], marker='s', label="Weekends(Sat-Sun)")
axes[0].set_title("Average Hourly taxi demand (Aug '26)")
axes[0].set_xlabel("Hours")
axes[0].set_ylabel("Mean number of pickups")
axes[0].set_xticks(range(0, 24, 2))
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# # Assigning infos to panel B (Demand on rainy and dry hours)
# axes[1].scatter(df['precipitation_lag_1'], df['pickup_count'])
# axes[1].set_xlabel("Precipitation m2")
# axes[1].set_ylabel("Mean number of pickups")
# axes[1].set_title("Taxi Demand vs. Previous Hour Rainfall")
# axes[1].grid(True, alpha=0.3)

# Panel B Alternative 1: Bar Chart of Mean Demand (Dry vs. Rainy)
means = [dry_hours["pickup_count"].mean(), rainy_hours["pickup_count"].mean()]
stds = [dry_hours["pickup_count"].std(), rainy_hours["pickup_count"].std()]
labels = [f"Dry\n(n={len(dry_hours)})", f"Rainy\n(n={len(rainy_hours)})"]

axes[1].bar(labels, means, yerr=stds, capsize=6, color=["#4C72B0", "#DD8452"], alpha=0.85, width=0.5)
axes[1].set_title("Average Taxi Demand: Dry vs. Rainy Previous Hour")
axes[1].set_ylabel("Mean Pickups per Hour")
axes[1].grid(True, axis="y", alpha=0.3)

# # Panel B: Distribution of Demand in Dry vs. Rainy Hours (Boxplot)
# axes[1].boxplot(
#     [dry_hours["pickup_count"], rainy_hours["pickup_count"]],
#     tick_labels=[f"Dry\n(n={len(dry_hours)})", f"Rainy\n(n={len(rainy_hours)})"],
#     patch_artist=True
# )
# axes[1].set_title("Taxi Demand: Dry vs. Rainy Previous Hour")
# axes[1].set_ylabel("Pickups per Hour")
# axes[1].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("figures/eda_august_overview.png", dpi=300)
print("\nSaved figure to figures/eda_august_overview.png")
plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

print("\n🔮 Starting Forecasting Process...")

# Load cleaned data
df = pd.read_csv("data/cleaned_data.csv")

# ✅ FIX: If Datetime exists, parse it — don’t overwrite with a fixed start
if "Datetime" in df.columns:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
else:
    # fallback if missing
    df["Datetime"] = pd.date_range(start=pd.Timestamp.now() - pd.Timedelta(minutes=10*len(df)),
                                   periods=len(df), freq="10T")

df.set_index("Datetime", inplace=True)

# Add time-based & cyclical features
df["Hour"] = df.index.hour
df["Day"] = df.index.day
df["Month"] = df.index.month
df["Weekday"] = df.index.weekday
df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

features = [
    "Temperature", "Humidity", "WindSpeed",
    "GeneralDiffuseFlows", "DiffuseFlows",
    "Hour", "Day", "Month", "Weekday",
    "Hour_sin", "Hour_cos", "Month_sin", "Month_cos"
]
zones = ["PowerConsumption_Zone1", "PowerConsumption_Zone2", "PowerConsumption_Zone3"]

# ✅ FIX: forecast starts after the last timestamp
future_steps = 24 * 6  # 24 hours (10-min intervals)
last_date = df.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(minutes=10), periods=future_steps, freq="10min")

future_df = pd.DataFrame(index=future_dates)
for f in ["Temperature", "Humidity", "WindSpeed", "GeneralDiffuseFlows", "DiffuseFlows"]:
    future_df[f] = df[f].iloc[-1]
future_df["Hour"] = future_df.index.hour
future_df["Day"] = future_df.index.day
future_df["Month"] = future_df.index.month
future_df["Weekday"] = future_df.index.weekday
future_df["Hour_sin"] = np.sin(2 * np.pi * future_df["Hour"] / 24)
future_df["Hour_cos"] = np.cos(2 * np.pi * future_df["Hour"] / 24)
future_df["Month_sin"] = np.sin(2 * np.pi * future_df["Month"] / 12)
future_df["Month_cos"] = np.cos(2 * np.pi * future_df["Month"] / 12)

for zone in zones:
    print(f"\n🔹 Forecasting for {zone}...")
    model_path = f"models/{zone}_best_model.pkl"

    if not os.path.exists(model_path):
        print(f"⚠️ Model not found for {zone}. Please train first.")
        continue

    model = joblib.load(model_path)
    print(f"✅ Loaded saved model for {zone}")

    last_known = df.copy()
    preds = []

    for i in range(future_steps):
        X_input = future_df.iloc[i][features].copy()

        # Add lag & rolling features dynamically
        for lag in [6, 12, 24, 48]:
            X_input[f"{zone}_lag{lag}"] = last_known[zone].iloc[-lag]
        X_input[f"{zone}_roll_mean_6"] = last_known[zone].iloc[-6:].mean()
        X_input[f"{zone}_roll_mean_24"] = last_known[zone].iloc[-24:].mean()

        X_df = pd.DataFrame([X_input])
        y_pred = model.predict(X_df)[0]
        preds.append(y_pred)
        new_row = pd.DataFrame({zone: [y_pred]}, index=[future_df.index[i]])
        last_known = pd.concat([last_known, new_row])

    future_df[zone] = preds

    # Combine and visualize
    combined = pd.concat([df.tail(100), future_df])
    plt.figure(figsize=(12, 6))
    plt.plot(df.tail(100).index, df[zone].tail(100), label="Historical", color="blue")
    plt.plot(future_df.index, preds, label="Forecast (Next 24h)", color="red", linewidth=2)

    # Add a smoothed moving average line
    smooth_line = pd.Series(preds).rolling(window=6).mean()
    plt.plot(future_df.index, smooth_line, label="Smoothed Trend", color="orange", linestyle="--")

    plt.title(f"{zone} - Next 24 Hours Forecast")
    plt.xlabel("Datetime")
    plt.ylabel("Power Consumption")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

future_df.to_csv("outputs/future_forecast.csv", index_label="Datetime")
print("\n✅ Forecasting complete! Results saved to 'outputs/future_forecast.csv'")






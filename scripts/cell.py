import joblib
import pandas as pd
import matplotlib.pyplot as plt
from data_preprocessing import load_and_clean_data
from feature_engineering import add_time_features, add_lag_features

# Load data
filepath = r"C:\Users\Anandubiju\OneDrive\Desktop\ml_power_project\PowerConsumption\data\powerconsumption.csv"
df = load_and_clean_data(filepath)
df = add_time_features(df)
df = add_lag_features(df, 'PowerConsumption_Zone1', lags=[6, 12, 24, 48])
df = df.dropna().reset_index(drop=True)

# Load model
model = joblib.load(r"models/PowerConsumption_Zone1_best_model.pkl")

# Features
features = ['Temperature', 'Humidity', 'WindSpeed', 'GeneralDiffuseFlows', 'DiffuseFlows',
            'Hour', 'Day', 'Month', 'Weekday',
            'PowerConsumption_Zone1_lag6', 'PowerConsumption_Zone1_lag12',
            'PowerConsumption_Zone1_lag24', 'PowerConsumption_Zone1_lag48',
            'PowerConsumption_Zone1_rolling_mean_6']



# Predictions
y_true = df['PowerConsumption_Zone1']
print("Model expects:", model.feature_names_in_)
print("Dataframe columns:", df.columns.tolist())
y_pred = model.predict(df[features])

# Plot
plt.figure(figsize=(12,6))
plt.plot(y_true.values[:300], label='Actual', color='blue')
plt.plot(y_pred[:300], '--', label='Predicted', color='red')
plt.title("Actual vs Predicted Power Consumption (Zone 1)")
plt.xlabel("Time Index")
plt.ylabel("Power Consumption")
plt.legend()
plt.tight_layout()
plt.show()
print(df.columns.tolist())





import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from data_preprocessing import load_and_clean_data
from feature_engineering import add_time_features

# -----------------------------------------------------------
# 🔹 Add Lag + Rolling Features with better smoothing
# -----------------------------------------------------------
def add_lag_features(df, zone, lags=[6, 12, 24, 48]):
    df = df.copy()
    for lag in lags:
        df[f"{zone}_lag{lag}"] = df[zone].shift(lag)
    df[f"{zone}_roll_mean_6"] = df[zone].shift(1).rolling(window=6).mean()
    df[f"{zone}_roll_mean_24"] = df[zone].shift(1).rolling(window=24).mean()
    return df


# -----------------------------------------------------------
# 🔹 Add Cyclical Encoding for Time (Improves seasonal learning)
# -----------------------------------------------------------
def add_cyclical_time_features(df):
    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    return df


# -----------------------------------------------------------
# 🔹 Train and Compare Models
# -----------------------------------------------------------
def train_and_compare_models(df, target_zone='PowerConsumption_Zone1'):
    print(f"\n🔹 Training models for {target_zone}")

    # Step 1: Feature Engineering
    df = add_lag_features(df, target_zone)
    df = add_cyclical_time_features(df)
    df = df.dropna().reset_index(drop=True)

    # Step 2: Feature Selection
    base_features = [
        'Temperature', 'Humidity', 'WindSpeed',
        'GeneralDiffuseFlows', 'DiffuseFlows',
        'Hour', 'Day', 'Month', 'Weekday',
        'Hour_sin', 'Hour_cos', 'Month_sin', 'Month_cos'
    ]
    lag_features = [col for col in df.columns if target_zone in col and col != target_zone]
    features = base_features + lag_features

    # Step 3: Train-Test Split (Last 10% holdout)
    split_idx = int(len(df) * 0.9)
    train_df, holdout_df = df.iloc[:split_idx], df.iloc[split_idx:]
    X_train_full, y_train_full = train_df[features], train_df[target_zone]
    X_holdout, y_holdout = holdout_df[features], holdout_df[target_zone]

    # Step 4: Define Models
    models = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42),
        "XGBRegressor": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, reg_alpha=0.5, random_state=42, n_jobs=-1, verbosity=0)
    }

    tscv = TimeSeriesSplit(n_splits=5)
    results = []
    best_model = None
    best_r2 = -float("inf")
    best_model_name = ""

    # Step 5: Cross-validation
    for name, model in models.items():
        fold_r2, fold_mae, fold_mse = [], [], []

        for train_idx, test_idx in tscv.split(train_df):
            X_train, X_test = train_df.iloc[train_idx][features], train_df.iloc[test_idx][features]
            y_train, y_test = train_df.iloc[train_idx][target_zone], train_df.iloc[test_idx][target_zone]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            fold_r2.append(r2_score(y_test, y_pred))
            fold_mae.append(mean_absolute_error(y_test, y_pred))
            fold_mse.append(mean_squared_error(y_test, y_pred))

        avg_r2, avg_mae, avg_mse = np.mean(fold_r2), np.mean(fold_mae), np.mean(fold_mse)
        print(f"✅ {name:<20} | CV R²: {avg_r2:.3f} | MAE: {avg_mae:.2f} | MSE: {avg_mse:.2f}")

        if avg_r2 > best_r2:
            best_r2, best_model, best_model_name = avg_r2, model, name

    # Step 6: Holdout Evaluation
    best_model.fit(X_train_full, y_train_full)
    y_pred_holdout = best_model.predict(X_holdout)

    holdout_r2 = r2_score(y_holdout, y_pred_holdout)
    holdout_mae = mean_absolute_error(y_holdout, y_pred_holdout)
    holdout_mse = mean_squared_error(y_holdout, y_pred_holdout)

    print(f"\n📊 Final Hold-out Results ({best_model_name}):")
    print(f"R²: {holdout_r2:.3f} | MAE: {holdout_mae:.2f} | MSE: {holdout_mse:.2f}")

    # Step 7: Save Model
    os.makedirs("models", exist_ok=True)
    model_path = f"models/{target_zone}_best_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"💾 Saved best model ({best_model_name}) → '{model_path}'")

    results.append({
        "Zone": target_zone,
        "Model": best_model_name,
        "MAE": round(holdout_mae, 2),
        "MSE": round(holdout_mse, 2),
        "R2_Score": round(holdout_r2, 3)
    })
    return results


if __name__ == "__main__":
    filepath = r"C:\Users\Anandubiju\OneDrive\Desktop\ml_power_project\PowerConsumption\data\powerconsumption.csv"
    df = load_and_clean_data(filepath)
    df = add_time_features(df)

    zones = ['PowerConsumption_Zone1', 'PowerConsumption_Zone2', 'PowerConsumption_Zone3']
    all_results = []

    for zone in zones:
        res = train_and_compare_models(df, zone)
        all_results.extend(res)

    results_df = pd.DataFrame(all_results)
    os.makedirs("outputs", exist_ok=True)
    results_df.to_csv("outputs/model_performance.csv", index=False)
    print("\n📊 Results saved to outputs/model_performance.csv")





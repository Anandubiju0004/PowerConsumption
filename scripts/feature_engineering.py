import pandas as pd

def add_time_features(df):
    """
    Add useful time-based features for analysis and modeling.
    """
    df['Hour'] = df.index.hour
    df['Day'] = df.index.day
    df['Month'] = df.index.month
    df['Weekday'] = df.index.dayofweek  # 0 = Monday, 6 = Sunday
    return df

import pandas as pd

def add_lag_features(df, col, lags=[6, 12, 24, 48]):
    """
    Adds lag and rolling mean features for the specified column.
    """
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Add rolling mean (same as used in training)
    df[f"{col}_rolling_mean_6"] = df[col].shift(1).rolling(window=6).mean()

    return df



if __name__ == "__main__":
    # Load preprocessed data
    from data_preprocessing import load_and_clean_data

    filepath = r"C:\Users\Anandubiju\OneDrive\Desktop\ml_power_project\PowerConsumption\data\powerconsumption.csv"
    df = load_and_clean_data(filepath)

    # Add time features
    df = add_time_features(df)
    print("✅ Time-based features added successfully!")
    print(df[['Hour', 'Day', 'Month', 'Weekday']].head())

    # ✅ Save the processed dataset
    df.to_csv("data/cleaned_data.csv")
    print("✅ Cleaned data saved to 'data/cleaned_data.csv'")


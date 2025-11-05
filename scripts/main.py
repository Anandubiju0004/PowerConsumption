from data_preprocessing import load_and_clean_data
from feature_engineering import add_time_features
from visualization import plot_time_series, plot_correlation_heatmap, plot_feature_relationships
from model_training import train_and_compare_models
import os

def main():
    """
    End-to-end pipeline: Load data → Feature engineering → Visualization → Model training
    """
    print("🚀 Starting Power Consumption Forecasting Pipeline...\n")

    # 1️⃣ Load & clean data
    filepath = r"C:\Users\Anandubiju\OneDrive\Desktop\ml_power_project\PowerConsumption\data\powerconsumption.csv"
    df = load_and_clean_data(filepath)
    print("✅ Data loaded successfully!\n")

    # 2️⃣ Add time-based features
    df = add_time_features(df)
    print("✅ Time-based features added!\n")

    # ✅ NEW — Save the processed data for forecasting.py
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/cleaned_data.csv", index=False)
    print("💾 Cleaned data saved to 'data/cleaned_data.csv'\n")

    # 3️⃣ Visualizations
    print("📊 Generating visualizations...")
    plot_time_series(df, zone='PowerConsumption_Zone1')
    plot_correlation_heatmap(df)

    features = ['Temperature', 'Humidity', 'GeneralDiffuseFlows']
    zones = ['PowerConsumption_Zone1', 'PowerConsumption_Zone2', 'PowerConsumption_Zone3']
    plot_feature_relationships(df, features, zones)
    print("✅ Visualization complete!\n")

    # 4️⃣ Model Training
    print("🤖 Training regression models...\n")
    for zone in zones:
        print("=" * 50)
        train_and_compare_models(df, target_zone=zone)

    print("\n🎯 Pipeline completed successfully!")


if __name__ == "__main__":
    main()

import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import load_and_clean_data
from feature_engineering import add_time_features

def plot_time_series(df, zone='PowerConsumption_Zone1'):
    """
    Plot power consumption over time for a specific zone.
    """
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x=df.index, y=zone)
    plt.title(f'{zone} Power Consumption Over Time')
    plt.xlabel('Time')
    plt.ylabel('Power Consumption')
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(df):
    """
    Display a correlation heatmap for all numeric features.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Between Variables')
    plt.tight_layout()
    plt.show()


def plot_feature_relationships(df, features, zones):
    """
    Create scatter plots between features and power consumption zones.
    """
    for zone in zones:
        plt.figure(figsize=(16, 4))
        for i, feature in enumerate(features, 1):
            plt.subplot(1, 3, i)
            sns.scatterplot(x=feature, y=zone, data=df)
            plt.title(f'{feature} vs {zone}')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Load and prepare data
    filepath = r"C:\Users\Anandubiju\OneDrive\Desktop\ml_power_project\PowerConsumption\data\powerconsumption.csv"
    df = load_and_clean_data(filepath)
    df = add_time_features(df)

    # Generate plots
    print("✅ Generating visualizations...")
    plot_time_series(df, zone='PowerConsumption_Zone1')
    plot_correlation_heatmap(df)

    features = ['Temperature', 'Humidity', 'GeneralDiffuseFlows']
    zones = ['PowerConsumption_Zone1', 'PowerConsumption_Zone2', 'PowerConsumption_Zone3']
    plot_feature_relationships(df, features, zones)

import pandas as pd

def plot_forecast_results():
    forecast_df = pd.read_csv("outputs/future_forecast.csv", parse_dates=['Unnamed: 0'], index_col='Unnamed: 0')

    plt.figure(figsize=(12, 6))
    plt.plot(forecast_df.index, forecast_df['PowerConsumption_Zone1'], label='Zone 1')
    plt.plot(forecast_df.index, forecast_df['PowerConsumption_Zone2'], label='Zone 2')
    plt.plot(forecast_df.index, forecast_df['PowerConsumption_Zone3'], label='Zone 3')
    plt.title("Power Consumption Forecast (Next 24 Hours)")
    plt.xlabel("Datetime")
    plt.ylabel("Power Consumption")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ...
    print("✅ Generating visualizations...")
    plot_time_series(df, zone='PowerConsumption_Zone1')
    plot_correlation_heatmap(df)
    plot_feature_relationships(df, features, zones)

    # Plot forecast results
    plot_forecast_results()

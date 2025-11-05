import streamlit as st
import subprocess
import time
import pandas as pd
import os
import subprocess
import matplotlib.pyplot as plt
import time
import requests
from scipy.ndimage import gaussian_filter1d

# -------------------- Force Cache Clear --------------------
st.cache_data.clear()

# -------------------- Page Setup --------------------
st.set_page_config(page_title="Power Consumption Forecasting", layout="wide")
st.title("⚡ Power Consumption Forecast Dashboard")

st.write("")

# 🔄 Refresh Forecast Button
if st.button("🔄 Refresh Forecast Data"):
    with st.spinner("Updating forecast data... Please wait ⏳"):
        # Run main.py to generate new data
        subprocess.run(["python", "scripts/main.py"], check=True)
        time.sleep(2)
    st.success("✅ Forecast data updated successfully!")
    st.rerun()


# -------------------- File Paths --------------------
forecast_path = "outputs/future_forecast.csv"
performance_path = "outputs/model_performance.csv"
historical_path = "data/cleaned_data.csv"  # optional: historical data

# -------------------- Load CSV (no caching) --------------------
def load_csv(path):
    return pd.read_csv(path)

# -------------------- Load Forecast Data --------------------
if not os.path.exists(forecast_path):
    st.error("⚠️ No forecast file found. Please run forecasting.py first.")
else:
    df_forecast = load_csv(forecast_path)

    # Ensure Datetime column exists
    if 'Datetime' not in df_forecast.columns:
        df_forecast['Datetime'] = pd.date_range(start=pd.Timestamp.now(), periods=len(df_forecast), freq='H')

    st.success("✅ Forecast data loaded successfully!")
    st.info(f"🕒 Forecast last updated: {time.ctime(os.path.getmtime(forecast_path))}")

    with st.expander("📊 View Forecast Data"):
        st.dataframe(df_forecast.tail(20))

    # Zone selection
    zones = [col for col in df_forecast.columns if "Zone" in col]
    selected_zone = st.selectbox("Select a Zone", zones)

    # -------------------- Combined Plot --------------------
    st.subheader(f"📈 {selected_zone}: Historical + 24h Forecast with Smoothed Trend")

    if os.path.exists(historical_path):
        df_hist = pd.read_csv(historical_path)
        if "Datetime" in df_hist.columns:
            df_hist["Datetime"] = pd.to_datetime(df_hist["Datetime"])
        else:
            df_hist["Datetime"] = pd.date_range(
                start=pd.Timestamp.now() - pd.Timedelta(minutes=10 * len(df_hist)),
                periods=len(df_hist), freq="10min"
            )

        if selected_zone not in df_hist.columns:
            st.error(f"⚠️ {selected_zone} not found in historical data.")
        else:
            # Combine and plot
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(df_hist["Datetime"].tail(100),
                    df_hist[selected_zone].tail(100),
                    label="Historical", color="blue")

            df_forecast["Datetime"] = pd.to_datetime(df_forecast["Datetime"])
            ax.plot(df_forecast["Datetime"],
                    df_forecast[selected_zone],
                    label="Forecast (Next 24h)", color="red", linewidth=2)

            smooth_line = pd.Series(df_forecast[selected_zone]).rolling(window=6).mean()
            ax.plot(df_forecast["Datetime"], smooth_line,
                    label="Smoothed Trend", color="orange", linestyle="--")

            ax.set_title(f"{selected_zone} - Next 24 Hours Forecast")
            ax.set_xlabel("Datetime")
            ax.set_ylabel("Power Consumption")
            ax.legend()
            ax.grid(True)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)

    else:
        # No historical data → show forecast only
        fig, ax = plt.subplots(figsize=(12, 6))
        df_forecast["Datetime"] = pd.to_datetime(df_forecast["Datetime"])
        ax.plot(df_forecast["Datetime"], df_forecast[selected_zone],
                color='red', label='Forecast (Next 24h)')
        smoothed = gaussian_filter1d(df_forecast[selected_zone], sigma=2)
        ax.plot(df_forecast['Datetime'], smoothed,
                color='orange', linestyle='--', label='Smoothed Trend')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

    # -------------------- Live Simulation --------------------
    st.subheader("⚡ Real-Time Simulation (Demo Mode)")
    simulate = st.checkbox("Enable live update (simulated)")

    if simulate:
        placeholder = st.empty()
        for i in range(10):
            latest_val = df_forecast[selected_zone].iloc[i % len(df_forecast)]
            placeholder.metric(f"Live {selected_zone}", f"{latest_val:.2f} kWh")
            time.sleep(1)

    # -------------------- What-If Analysis --------------------
    st.divider()
    st.subheader("🔧 What-If Analysis (Adjust Environmental Factors)")

    temp = st.slider("Temperature (°C)", 10, 45, 25)
    humidity = st.slider("Humidity (%)", 10, 100, 60)
    wind = st.slider("Wind Speed (m/s)", 0, 15, 5)
    diffuse = st.slider("General Diffuse Flow", 0, 500, 200)

    if st.button("Predict Power Consumption (Demo)"):
        predicted_power = (temp * 0.3 + humidity * 0.1 + wind * 0.05 + diffuse * 0.02)
        st.success(f"⚙️ Estimated Power Consumption: {predicted_power:.2f} kWh")

    # -------------------- Weather Integration --------------------
    st.divider()
    st.subheader("🌦️ Live Weather Data (Optional)")
    if st.checkbox("Fetch current weather from OpenWeatherMap"):
        api_key = "YOUR_API_KEY"  # <-- replace with your OpenWeatherMap API key
        city = st.text_input("Enter City Name", "Kochi")
        if st.button("Fetch Weather"):
            url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
            data = requests.get(url).json()
            if data.get("cod") == 200:
                st.write(f"🌡️ Temperature: {data['main']['temp']} °C")
                st.write(f"💧 Humidity: {data['main']['humidity']} %")
                st.write(f"🌬️ Wind Speed: {data['wind']['speed']} m/s")
            else:
                st.error("City not found or API error!")

    # -------------------- Download Option --------------------
    st.divider()
    st.download_button(
        label="📥 Download Forecast (CSV)",
        data=df_forecast.to_csv(index=False).encode('utf-8'),
        file_name='power_forecast.csv',
        mime='text/csv'
    )

# -------------------- Model Performance --------------------
if os.path.exists(performance_path):
    perf_df = load_csv(performance_path)
    st.subheader("🏆 Model Performance Summary")
    st.dataframe(perf_df)

# -------------------- Rerun Forecasting --------------------
st.divider()
if st.button("🔁 Run Forecast Again"):
    with st.spinner("Running forecasting..."):
        subprocess.run(["python", "scripts/forecasting.py"])
    st.success("✅ Forecasting completed! Refreshing view with new results...")
    time.sleep(1)
    st.rerun()



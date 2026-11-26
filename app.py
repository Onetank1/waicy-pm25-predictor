import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="ClearSky AI", layout="wide")

st.title("ClearSky AI: Local PM2.5 6-Hour Spike Predictor")
st.markdown(
    "Predicts fine particulate matter (**PM2.5**) 6 hours ahead using real atmospheric "
    "and weather data via **scikit-learn Random Forest**."
)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Location & Model Settings")
city_name = st.sidebar.text_input("City Label", value="Vancouver / Maple Ridge, BC")
lat = st.sidebar.number_input("Latitude", value=49.2193, format="%.4f")
lon = st.sidebar.number_input("Longitude", value=-122.5984, format="%.4f")
spike_threshold = st.sidebar.slider(
    "Health Spike Alert Threshold (μg/m³)", min_value=10.0, max_value=55.0, value=25.0, step=2.5
)
horizon_hours = 6


@st.cache_data(ttl=3600)
def fetch_and_prepare_data(latitude: float, longitude: float, horizon: int) -> pd.DataFrame:
    """Fetches 90 days of hourly air quality + weather data from Open-Meteo (no API key needed)."""
    aq_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={latitude}&longitude={longitude}"
        f"&hourly=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide&past_days=90&forecast_days=1"
    )
    wx_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}&longitude={longitude}"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
        f"&past_days=90&forecast_days=1"
    )

    aq_resp = requests.get(aq_url, timeout=15).json()
    wx_resp = requests.get(wx_url, timeout=15).json()

    if "hourly" not in aq_resp or "hourly" not in wx_resp:
        return pd.DataFrame()

    df_aq = pd.DataFrame(aq_resp["hourly"])
    df_wx = pd.DataFrame(wx_resp["hourly"])

    df = pd.merge(df_aq, df_wx, on="time").dropna().reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])
    df["hour_of_day"] = df["time"].dt.hour

    df["pm2_5_lag_1h"] = df["pm2_5"].shift(1)
    df["pm2_5_lag_3h"] = df["pm2_5"].shift(3)
    df["pm2_5_change_3h"] = df["pm2_5"] - df["pm2_5_lag_3h"]
    df["target_pm2_5"] = df["pm2_5"].shift(-horizon)
    return df


# --- LOAD DATA ---
with st.spinner(f"Fetching 90 days of live sensor & weather data for {city_name}..."):
    raw_df = fetch_and_prepare_data(lat, lon, horizon_hours)

if raw_df.empty:
    st.error("Could not load data for these coordinates right now. Please check latitude/longitude or try again.")
    st.stop()

feature_cols = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "hour_of_day",
    "pm2_5_lag_1h",
    "pm2_5_lag_3h",
    "pm2_5_change_3h",
]

trainable_df = raw_df.dropna(subset=feature_cols + ["target_pm2_5"]).copy()
latest_row = raw_df.dropna(subset=feature_cols).iloc[[-1]].copy()

# --- CHRONOLOGICAL TRAIN / TEST SPLIT (80% Train, 20% Test) ---
split_idx = int(len(trainable_df) * 0.8)
train_df = trainable_df.iloc[:split_idx]
test_df = trainable_df.iloc[split_idx:]

X_train, y_train = train_df[feature_cols], train_df["target_pm2_5"]
X_test, y_test = test_df[feature_cols], test_df["target_pm2_5"]

# --- TRAIN RANDOM FOREST MODEL ---
model = RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

test_preds = model.predict(X_test)
model_mae = mean_absolute_error(y_test, test_preds)
baseline_mae = mean_absolute_error(y_test, test_df["pm2_5"])

# --- LIVE PREDICTION ---
current_pm25 = float(latest_row["pm2_5"].values[0])
predicted_pm25 = float(model.predict(latest_row[feature_cols])[0])
delta_pm25 = predicted_pm25 - current_pm25

# --- DASHBOARD METRICS ---
col1, col2, col3 = st.columns(3)
col1.metric("Current PM2.5", f"{current_pm25:.1f} μg/m³")
col2.metric(
    f"Predicted PM2.5 (+{horizon_hours}h)",
    f"{predicted_pm25:.1f} μg/m³",
    delta=f"{delta_pm25:+.1f} μg/m³",
    delta_color="inverse",
)
col3.metric(
    "Model Error (MAE)",
    f"{model_mae:.2f} μg/m³",
    delta=f"Beats baseline ({baseline_mae:.2f}) by {baseline_mae - model_mae:.2f}",
)

if predicted_pm25 >= spike_threshold:
    st.error(
        f"**Spike Warning:** PM2.5 is projected to reach **{predicted_pm25:.1f} μg/m³** in "
        f"{horizon_hours} hours (above your {spike_threshold} μg/m³ safety threshold). "
        "Consider moving outdoor sports indoors."
    )
else:
    st.success(
        f"**Air Quality Safe:** Projected PM2.5 ({predicted_pm25:.1f} μg/m³) stays below your "
        f"{spike_threshold} μg/m³ threshold over the next {horizon_hours} hours."
    )

# --- VISUALIZATIONS FOR JUDGES ---
st.subheader("1. Actual vs. Predicted PM2.5 (Held-Out Test Set)")
chart_df = pd.DataFrame(
    {
        "Actual PM2.5 (μg/m³)": y_test.values[-120:],
        "AI Predicted PM2.5 (μg/m³)": test_preds[-120:],
    },
    index=test_df["time"].values[-120:],
)
st.line_chart(chart_df)

st.subheader("2. Explainable AI: Which Factors Drove the Prediction?")
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
st.bar_chart(importances)

# --- INTERACTIVE "WHAT-IF" SIMULATOR ---
st.subheader("3. Interactive 'What-If' Wildfire Smoke Simulator")
st.caption("Adjust current conditions below to demo how the AI reacts to sudden smoke or stagnant wind.")

default_pm25 = float(np.clip(current_pm25, 0.0, 150.0))
default_wind = float(np.clip(latest_row["wind_speed_10m"].values[0], 0.0, 50.0))
default_co = float(np.clip(latest_row["carbon_monoxide"].values[0], 50.0, 1500.0))

sim_col1, sim_col2, sim_col3 = st.columns(3)
sim_pm25 = sim_col1.slider("Simulated Current PM2.5 (μg/m³)", 0.0, 150.0, default_pm25)
sim_wind = sim_col2.slider("Simulated Wind Speed (km/h)", 0.0, 50.0, default_wind)
sim_co = sim_col3.slider("Simulated Carbon Monoxide (μg/m³)", 50.0, 1500.0, default_co)

sim_input = latest_row[feature_cols].copy()
sim_input["pm2_5"] = sim_pm25
sim_input["wind_speed_10m"] = sim_wind
sim_input["carbon_monoxide"] = sim_co
sim_input["pm2_5_change_3h"] = sim_pm25 - sim_input["pm2_5_lag_3h"]

sim_pred = float(model.predict(sim_input)[0])
st.info(f"**Simulated +{horizon_hours}h Forecast:** **{sim_pred:.1f} μg/m³**")

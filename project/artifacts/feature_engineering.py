import pandas as pd
import numpy as np
import requests
import os

def fetch_weather_data(start_date, end_date, latitude=28.3670, longitude=79.4304):
    print("🌤️ Fetching weather data from Open-Meteo ...")

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={latitude}&longitude={longitude}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=temperature_2m&timezone=Asia%2FKolkata"
    )

    response = requests.get(url)
    data = response.json()

    df_weather = pd.DataFrame({
        "timestamp": pd.to_datetime(data["hourly"]["time"]),
        "temperature": data["hourly"]["temperature_2m"]
    })

    df_weather.set_index("timestamp", inplace=True)

    # ✅ Ensure weather index is timezone-aware (Asia/Kolkata)
    if df_weather.index.tz is None:
        df_weather.index = df_weather.index.tz_localize("Asia/Kolkata")

    print(f"✅ Weather data fetched: {len(df_weather)} hours")
    return df_weather


def create_features(input_path, output_path, with_weather=True):
    print(f"Loading cleaned data from {input_path}")
    df = pd.read_csv(input_path, parse_dates=['timestamp'], index_col='timestamp')
    df = df.sort_index()

    # ✅ Ensure main data index is timezone-aware (Asia/Kolkata)
    if df.index.tz is None:
        df.index = df.index.tz_localize("Asia/Kolkata")

    # --- Time-based features ---
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # --- Lag features ---
    for lag in [1, 2, 3]:
        df[f"lag_{lag}"] = df["kwh"].shift(lag)

    # --- Rolling mean (24-hour) ---
    df["rolling_mean_24"] = df["kwh"].rolling(window=24, min_periods=1).mean()

    # --- Weather data (optional) ---
    if with_weather:
        start_date = str(df.index.min().date())
        end_date = str(df.index.max().date())
        weather_df = fetch_weather_data(start_date, end_date)

        # ✅ Ensure both have matching timezone info
        if weather_df.index.tz is None:
            weather_df.index = weather_df.index.tz_localize("Asia/Kolkata")
        else:
            weather_df = weather_df.tz_convert("Asia/Kolkata")

        df = df.merge(weather_df, left_index=True, right_index=True, how="left")

    # Drop rows with missing lag values (from shifting)
    df = df.dropna()

    # Save processed dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path)

    print(f"✅ Feature dataset saved to: {output_path}")
    print(f"Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    create_features(
        input_path="artifacts/fast_track/clean_hourly_final.csv",
        output_path="artifacts/fast_track/ml_features.csv",
        with_weather=True
    )

import pandas as pd
import numpy as np
import os

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

def smape(y_true, y_pred):
    denom = np.abs(y_true) + np.abs(y_pred)
    denom[denom == 0] = 1e-8
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / denom)

def baseline_forecast(input_path, save_dir):
    print(f"Loading cleaned data from {input_path}")
    df = pd.read_csv(input_path, parse_dates=['timestamp'], index_col='timestamp')
    df = df.sort_index()

    # Select last 8 days (7 for reference, 1 for forecast)
    last_date = df.index.max()
    start_date = last_date - pd.Timedelta(days=8)
    df_last8 = df.loc[start_date:last_date]

    # Create baseline forecast: same hour previous day
    forecast = df_last8.copy()
    forecast['yhat'] = forecast['kwh'].shift(24)  # same hour previous day

    # The target day (last 24 hours)
    target_day = forecast.index.date[-1]
    df_forecast_day = forecast.loc[forecast.index.date == target_day]

    # Drop rows where previous day value missing
    df_forecast_day = df_forecast_day.dropna(subset=['yhat', 'kwh'])

    # Metrics
    y_true = df_forecast_day['kwh'].values
    y_pred = df_forecast_day['yhat'].values

    results = {
        "MAE": mae(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred)
    }

    print("\n📊 Baseline Forecast Metrics:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    # Save forecast and metrics
    os.makedirs(save_dir, exist_ok=True)
    forecast_save_path = os.path.join(save_dir, "baseline_forecast.csv")
    metrics_save_path = os.path.join(save_dir, "baseline_metrics.csv")

    df_forecast_day[['kwh', 'yhat']].to_csv(forecast_save_path, index_label='timestamp')
    pd.DataFrame([results]).to_csv(metrics_save_path, index=False)

    print(f"\n✅ Baseline forecast saved to {forecast_save_path}")
    print(f"✅ Baseline metrics saved to {metrics_save_path}")

    return results


if __name__ == "__main__":
    baseline_forecast(
        input_path="artifacts/fast_track/clean_hourly_final.csv",
        save_dir="artifacts/fast_track/"
    )

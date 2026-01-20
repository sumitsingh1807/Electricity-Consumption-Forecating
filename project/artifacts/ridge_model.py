import pandas as pd
import numpy as np
import os
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# ---------- Metrics ----------
def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

def smape(y_true, y_pred):
    denom = np.abs(y_true) + np.abs(y_pred)
    denom[denom == 0] = 1e-8
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / denom)

# ---------- Forecast Function ----------
def ridge_forecast(input_path, save_dir):
    print(f"📘 Loading feature data from {input_path}")
    df = pd.read_csv(input_path, parse_dates=['timestamp'], index_col='timestamp')
    df = df.sort_index()

    # Split last 8 days → 7 for train, 1 for test
    last_date = df.index.max()
    start_date = last_date - pd.Timedelta(days=8)
    df_last8 = df.loc[start_date:last_date]

    train = df_last8.iloc[:-24]   # 7 days = training
    test  = df_last8.iloc[-24:]   # last 24 hours = forecast target

    # Features (X) and target (y)
    feature_cols = [c for c in df.columns if c != "kwh"]
    X_train, y_train = train[feature_cols], train["kwh"]

    # Model pipeline (scaler + ridge)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    print("✅ Ridge model trained successfully.")

    # Recursive 24-hour forecasting
    preds = []
    hist = train.copy()

    for i in range(24):
        # Prepare features for current forecast step
        current_row = hist.iloc[-1].copy()
        current_hour = (hist.index[-1] + pd.Timedelta(hours=1))
        row_dict = {
            "hour": current_hour.hour,
            "dayofweek": current_hour.dayofweek,
            "hour_sin": np.sin(2 * np.pi * current_hour.hour / 24),
            "hour_cos": np.cos(2 * np.pi * current_hour.hour / 24),
        }

        # Get lag/rolling/temp features dynamically
        for lag in [1, 2, 3]:
            row_dict[f"lag_{lag}"] = hist["kwh"].iloc[-lag]
        row_dict["rolling_mean_24"] = hist["kwh"].iloc[-24:].mean()
        if "temperature" in hist.columns:
            # Use last available temperature as proxy for forecast hour
            row_dict["temperature"] = hist["temperature"].iloc[-1]

        X_pred = pd.DataFrame([row_dict])
        yhat = model.predict(X_pred)[0]
        preds.append((current_hour, yhat))

        # Append predicted row for next iteration
        temp_row = X_pred.copy()
        temp_row["kwh"] = yhat
        temp_row.index = [current_hour]
        hist = pd.concat([hist, temp_row])

    # Build forecast DataFrame
    df_forecast = pd.DataFrame(preds, columns=["timestamp", "yhat"])
    df_forecast.set_index("timestamp", inplace=True)
    df_forecast["y_true"] = test["kwh"].values[:len(df_forecast)]  # align if lengths match

    # Metrics
    y_true = df_forecast["y_true"].dropna().values
    y_pred = df_forecast["yhat"].iloc[:len(y_true)].values
    results = {
        "MAE": mae(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred)
    }

    print("\n📊 Ridge Model Metrics:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    # Save outputs
    os.makedirs(save_dir, exist_ok=True)
    forecast_path = os.path.join(save_dir, "ridge_forecast.csv")
    metrics_path  = os.path.join(save_dir, "ridge_metrics.csv")

    df_forecast.to_csv(forecast_path, index_label="timestamp")
    pd.DataFrame([results]).to_csv(metrics_path, index=False)

    print(f"\n✅ Forecast saved at: {forecast_path}")
    print(f"✅ Metrics saved at:  {metrics_path}")
    return results


if __name__ == "__main__":
    ridge_forecast(
        input_path="artifacts/fast_track/ml_features.csv",
        save_dir="artifacts/fast_track/"
    )

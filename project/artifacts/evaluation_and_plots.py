import pandas as pd
import matplotlib.pyplot as plt
import os

def evaluation_and_plots(artifacts_dir="artifacts/fast_track/"):
    # --- Load data ---
    baseline_forecast = pd.read_csv(os.path.join(artifacts_dir, "baseline_forecast.csv"), parse_dates=["timestamp"])
    ridge_forecast = pd.read_csv(os.path.join(artifacts_dir, "ridge_forecast.csv"), parse_dates=["timestamp"])
    baseline_metrics = pd.read_csv(os.path.join(artifacts_dir, "baseline_metrics.csv"))
    ridge_metrics = pd.read_csv(os.path.join(artifacts_dir, "ridge_metrics.csv"))

    # --- Load actuals (for last few days) ---
    df = pd.read_csv(os.path.join(artifacts_dir, "clean_hourly_final.csv"), parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    last_days = df.iloc[-(24*3):].copy()  # last 3 days of actuals

    # --- Create plots directory ---
    plots_dir = os.path.join(artifacts_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # ---------- Plot 1: Last 3 days + forecast overlay ----------
    plt.figure(figsize=(10,5))
    plt.plot(last_days.index, last_days["kwh"], label="Actual (Last 3 Days)", color="black", linewidth=2)
    plt.plot(baseline_forecast["timestamp"], baseline_forecast["yhat"], label="Baseline Forecast", linestyle="--")
    plt.plot(ridge_forecast["timestamp"], ridge_forecast["yhat"], label="Ridge Forecast", linestyle="--")
    plt.title("Actual vs Forecast (Last 3 Days + Next 24 Hours)")
    plt.xlabel("Timestamp")
    plt.ylabel("Energy Consumption (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "forecast_overlay.png"))
    plt.close()

    # ---------- Plot 2: Metrics Comparison ----------
    metrics_df = pd.concat([
        baseline_metrics.assign(model="Baseline"),
        ridge_metrics.assign(model="Ridge")
    ])
    metrics_df = metrics_df.set_index("model")
    metrics_df.to_csv(os.path.join(plots_dir, "combined_metrics.csv"))

    # Bar plot of metrics
    metrics_df.plot(kind="bar", figsize=(7,4))
    plt.title("Model Performance Comparison")
    plt.ylabel("Error Value")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "model_comparison.png"))
    plt.close()

    print(f"✅ Plots and metrics comparison saved in {plots_dir}")


if __name__ == "__main__":
    evaluation_and_plots("artifacts/fast_track/")

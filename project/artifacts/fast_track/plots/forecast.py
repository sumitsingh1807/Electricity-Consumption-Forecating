import argparse
import os

import sys
import os

# Add parent directories to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..', '..', '..')
fast_track_dir = os.path.join(current_dir, '..')
artifacts_dir = os.path.join(project_root, 'artifacts')

sys.path.extend([project_root, fast_track_dir, artifacts_dir])

from data_preprocessing import load_and_prepare_bareilly_data
from handle_gaps_outliers import handle_gaps_and_outliers
from baseline_model import baseline_forecast
from feature_engineering import create_features
from ridge_model import ridge_forecast
from evaluation_and_plots import evaluation_and_plots


def run_pipeline(city="Bareilly", with_weather=True):
    artifacts_dir = "artifacts/fast_track/"
    os.makedirs(artifacts_dir, exist_ok=True)

    print(f"\n🚀 Starting Smart Shopping Assistant Forecast Pipeline for {city}\n")

    # ---- Phase 1 ----
    print("📘 Phase 1: Loading & preparing data ...")
    file_paths = [
        "data/Bareilly_2020.csv",
        "data/Bareilly_2021.csv"
    ]
    load_and_prepare_bareilly_data(file_paths, f"{artifacts_dir}/clean_hourly.csv")

    # ---- Phase 2 ----
    print("\n📘 Phase 2: Handling gaps & outliers ...")
    handle_gaps_and_outliers(
        input_path=f"{artifacts_dir}/clean_hourly.csv",
        output_path=f"{artifacts_dir}/clean_hourly_final.csv",
        logs_dir=artifacts_dir
    )

    # ---- Phase 3 ----
    print("\n📘 Phase 3: Baseline forecast ...")
    baseline_forecast(
        input_path=f"{artifacts_dir}/clean_hourly_final.csv",
        save_dir=artifacts_dir
    )

    # ---- Phase 4 ----
    print("\n📘 Phase 4: Feature engineering (with weather)" if with_weather else "\n📘 Phase 4: Feature engineering (no weather)")
    create_features(
        input_path=f"{artifacts_dir}/clean_hourly_final.csv",
        output_path=f"{artifacts_dir}/ml_features.csv",
        with_weather=with_weather
    )

    # ---- Phase 5 ----
    print("\n📘 Phase 5: Ridge regression forecast ...")
    ridge_forecast(
        input_path=f"{artifacts_dir}/ml_features.csv",
        save_dir=artifacts_dir
    )

    # ---- Phase 6 ----
    print("\n📘 Phase 6: Evaluation & plots ...")
    evaluation_and_plots(artifacts_dir)

    print("\n✅ Pipeline completed successfully!")
    print(f"All outputs saved in: {artifacts_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run end-to-end forecasting pipeline.")
    parser.add_argument("--city", type=str, default="Bareilly", help="City name (default: Bareilly)")
    parser.add_argument("--with_weather", type=str, default="true", help="Include weather features (true/false)")
    args = parser.parse_args()

    with_weather = args.with_weather.lower() == "true"
    run_pipeline(city=args.city, with_weather=with_weather)

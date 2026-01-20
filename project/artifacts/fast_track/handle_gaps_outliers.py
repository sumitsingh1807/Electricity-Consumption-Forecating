import pandas as pd
import numpy as np
import json
import os

def handle_gaps_and_outliers(input_path, output_path, logs_dir):
    print(f"Loading hourly data from {input_path}")
    df = pd.read_csv(input_path, parse_dates=['timestamp'], index_col='timestamp')

    # ensure sorted index
    df = df.sort_index()

    # --- Step 1: Create continuous hourly index
    full_index = pd.date_range(df.index.min(), df.index.max(), freq='H', tz=df.index.tz)
    df = df.reindex(full_index)
    gap_info = {}
    gap_info['total_missing_hours'] = int(df['kwh'].isna().sum())

    # --- Step 2: Fill small gaps (<=3 consecutive NaNs)
    df['kwh_interp'] = df['kwh'].interpolate(limit=3, limit_direction='both')
    small_fills = df['kwh_interp'].notna().sum() - df['kwh'].notna().sum()
    gap_info['small_gaps_filled_linear'] = int(small_fills)

    # --- Step 3: For larger gaps (4–24 h), use hourly median of last 7 days
    df['hour'] = df.index.hour
    hourly_medians = df.groupby('hour')['kwh_interp'].transform(lambda x: x.rolling(7*24, min_periods=1).median())
    mask_large = df['kwh_interp'].isna()
    df.loc[mask_large, 'kwh_interp'] = hourly_medians[mask_large]
    large_fills = df['kwh_interp'].notna().sum() - (df['kwh_interp'].notna().sum() - mask_large.sum())
    gap_info['medium_gaps_filled_median'] = int(large_fills)

    # Final column
    df['kwh_filled'] = df['kwh_interp']

    # --- Step 4: Outlier capping
    lo, hi = df['kwh_filled'].quantile([0.005, 0.995])
    df['kwh_capped'] = df['kwh_filled'].clip(lower=lo, upper=hi)
    outlier_info = {
        'low_cap': float(lo),
        'high_cap': float(hi),
        'num_capped_low': int((df['kwh_filled'] < lo).sum()),
        'num_capped_high': int((df['kwh_filled'] > hi).sum())
    }

    # --- Step 5: Save cleaned file
    final_df = df[['kwh_capped']].rename(columns={'kwh_capped': 'kwh'})
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index_label='timestamp')

    # --- Step 6: Save logs
    os.makedirs(logs_dir, exist_ok=True)
    with open(os.path.join(logs_dir, 'gap_log.json'), 'w') as f:
        json.dump(gap_info, f, indent=4)
    with open(os.path.join(logs_dir, 'outlier_log.json'), 'w') as f:
        json.dump(outlier_info, f, indent=4)

    print("✅ Gaps and outliers handled successfully!")
    print(f"Cleaned data saved at: {output_path}")
    print(f"Gap log and outlier log saved in {logs_dir}")

if __name__ == "__main__":
    handle_gaps_and_outliers(
        input_path="artifacts/fast_track/clean_hourly.csv",
        output_path="artifacts/fast_track/clean_hourly_final.csv",
        logs_dir="artifacts/fast_track/"
    )

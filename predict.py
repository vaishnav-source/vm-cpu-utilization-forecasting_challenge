import argparse
import os
import pandas as pd

HOLDOUT = 24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="challenge_data")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    path = os.path.join(args.data, "vm_cpu_readings.csv.gz")
    if not os.path.exists(path):
        path = os.path.join(args.data, "vm_cpu_readings.csv")
    df = pd.read_csv(path)

    # One row per 5-minute timestamp
    series = df.groupby("timestamp", as_index=False).agg(
        active_vm_count=("vm_id", "nunique"),
        aggregate_cpu_utilization=("avg_cpu", "mean"),
    )

    train = series.iloc[:-HOLDOUT]
    result = series.iloc[-HOLDOUT:][["timestamp"]].copy()

    # Naive forecast: repeat the last training value
    for column in ["active_vm_count", "aggregate_cpu_utilization"]:
        result[column] = train[column].iloc[-1]

    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()
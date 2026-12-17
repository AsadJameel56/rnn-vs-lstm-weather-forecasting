"""Predict next-day maximum temperature with the saved RNN and LSTM weights.

Examples:
    # Use the 14 days ending on a date present in the cleaned dataset:
    python src/predict.py --ending 2026-11-30

    # Use your own CSV with exactly 14 rows and columns
    # date,tmax_c,tmin_c,precipitation_mm,wind_max_kmh (oldest first):
    python src/predict.py --csv my_last_14_days.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_models, predict_tmax  # noqa: E402
from prepare_data import WINDOW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build_input(frame: pd.DataFrame, metadata: dict) -> dict:
    if len(frame) != WINDOW:
        raise SystemExit(f"Need exactly {WINDOW} days, got {len(frame)}.")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date")
    doy = frame["date"].dt.dayofyear.to_numpy(dtype=float)
    raw = np.column_stack([
        frame["tmax_c"].to_numpy(dtype=float),
        frame["tmin_c"].to_numpy(dtype=float),
        np.log1p(frame["precipitation_mm"].clip(lower=0).to_numpy(dtype=float)),
        frame["wind_max_kmh"].to_numpy(dtype=float),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    ])
    scaled = (raw - np.array(metadata["feature_mean"])) / np.array(metadata["feature_std"])
    return {
        "X": scaled.reshape(1, WINDOW, -1),
        "last_tmax": np.array([float(frame["tmax_c"].iloc[-1])]),
        "last_date": frame["date"].iloc[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ending", help="Last input date (YYYY-MM-DD) in the cleaned dataset")
    parser.add_argument("--csv", help="CSV with 14 daily rows (see docstring)")
    args = parser.parse_args()

    metadata = json.loads((ROOT / "models" / "metadata.json").read_text())
    if args.csv:
        frame = pd.read_csv(args.csv)
    else:
        ending = args.ending or "2026-11-30"
        clean = pd.read_csv(ROOT / "data" / "processed" / "lahore_weather_clean.csv",
                            parse_dates=["date"])
        frame = clean[clean["date"] <= pd.Timestamp(ending)].tail(WINDOW)
        if len(frame) < WINDOW:
            raise SystemExit(f"Not enough data on or before {ending}.")

    split = build_input(frame, metadata)
    models = load_models(metadata)
    print(f"Input: {WINDOW} days ending {split['last_date'].date()} "
          f"(last tmax {split['last_tmax'][0]:.1f} C)")
    print(f"Predicting tmax for {(split['last_date'] + pd.Timedelta(days=1)).date()}:")
    for name, model in models.items():
        pred = predict_tmax(model, split, metadata)[0]
        print(f"  {name.upper():4s} {pred:.2f} C")
    print(f"  Persistence (same as last day): {split['last_tmax'][0]:.2f} C")


if __name__ == "__main__":
    main()

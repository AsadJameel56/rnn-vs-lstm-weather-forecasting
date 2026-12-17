"""Clean the collected weather data and build chronological train/val/test splits.

Task: given the previous 14 days of weather, predict the next day's maximum
temperature (degC) in Lahore.

Design decisions (all documented in README.md / report):
- Features per day: tmax, tmin, log1p(precipitation), wind_max,
  sin/cos of day-of-year (seasonality). Precipitation is log-transformed
  because it is heavily right-skewed (mostly 0, occasional large values).
- The model target is the *change* in tmax from the last input day to the
  target day (delta = tmax[t+1] - tmax[t]); the reported prediction is
  tmax[t] + predicted delta. A persistence forecast is therefore delta = 0.
- Split is chronological by TARGET date, approx. 70% / 15% / 15%.
  Input windows only ever use days strictly before the target day, so a
  validation/test window may include input days from the previous period;
  that is past information only and does not leak the future.
- Feature/target standardisation statistics are fitted on the TRAIN period
  only. The sin/cos features are already in [-1, 1] and are left unscaled.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 14
FEATURES = ["tmax_c", "tmin_c", "precip_log1p", "wind_max_kmh", "doy_sin", "doy_cos"]
SCALED_FEATURES = ["tmax_c", "tmin_c", "precip_log1p", "wind_max_kmh"]
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # remainder is test


def load_and_clean(raw_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load raw CSV, sort, de-duplicate, reindex to a continuous daily grid."""
    df = pd.read_csv(raw_path, parse_dates=["date"])
    report = {"raw_rows": int(len(df))}

    df = df.sort_values("date")
    dup = int(df.duplicated(subset="date").sum())
    df = df.drop_duplicates(subset="date", keep="first")
    report["duplicate_dates_removed"] = dup

    full_index = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    missing_days = int(len(full_index) - len(df))
    df = df.set_index("date").reindex(full_index).rename_axis("date").reset_index()
    report["missing_calendar_days_inserted"] = missing_days
    report["missing_values_before_fill"] = {
        c: int(df[c].isna().sum())
        for c in ["tmax_c", "tmin_c", "precipitation_mm", "wind_max_kmh"]
    }

    # Short gaps: linear interpolation for temperatures/wind, 0 for rain.
    for col in ["tmax_c", "tmin_c", "wind_max_kmh"]:
        df[col] = df[col].interpolate(method="linear", limit_direction="both")
    df["precipitation_mm"] = df["precipitation_mm"].fillna(0.0)
    report["missing_values_after_fill"] = int(df.isna().sum().sum())

    df["precip_log1p"] = np.log1p(df["precipitation_mm"].clip(lower=0))
    doy = df["date"].dt.dayofyear.to_numpy(dtype=float)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    report["clean_rows"] = int(len(df))
    report["date_min"] = str(df["date"].min().date())
    report["date_max"] = str(df["date"].max().date())
    return df, report


def split_boundaries(n_targets: int) -> tuple[int, int]:
    """Return (train_end, val_end) indices into the list of target positions."""
    train_end = int(round(n_targets * TRAIN_FRAC))
    val_end = train_end + int(round(n_targets * VAL_FRAC))
    return train_end, val_end


def build_sequences(df: pd.DataFrame) -> dict:
    """Build (X, y_delta, target_dates, last_tmax, actual_tmax) for every target.

    Target position i (0-based row in df) ranges from WINDOW to len(df)-1;
    its input window is rows [i-WINDOW, i) and the last input day is i-1.
    """
    feats = df[FEATURES].to_numpy(dtype=np.float64)
    tmax = df["tmax_c"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    targets = np.arange(WINDOW, len(df))
    X = np.stack([feats[i - WINDOW:i] for i in targets])
    return {
        "X_raw": X,
        "y_delta": tmax[targets] - tmax[targets - 1],
        "target_dates": dates[targets],
        "last_tmax": tmax[targets - 1],
        "actual_tmax": tmax[targets],
        "target_pos": targets,
    }


def prepare(raw_path: Path | None = None) -> dict:
    """Full preparation; returns everything train/evaluate need."""
    raw_path = raw_path or ROOT / "data" / "raw" / "lahore_weather_raw.csv"
    df, clean_report = load_and_clean(raw_path)
    seq = build_sequences(df)
    n = len(seq["y_delta"])
    train_end, val_end = split_boundaries(n)
    slices = {
        "train": slice(0, train_end),
        "val": slice(train_end, val_end),
        "test": slice(val_end, n),
    }

    # Scaler fitted on TRAIN input days only (rows that feed train targets,
    # i.e. all daily rows up to the last train target's previous day).
    last_train_input_row = int(seq["target_pos"][train_end - 1]) - 1
    train_daily = df.iloc[: last_train_input_row + 1]
    mean = np.zeros(len(FEATURES))
    std = np.ones(len(FEATURES))
    for j, name in enumerate(FEATURES):
        if name in SCALED_FEATURES:
            mean[j] = float(train_daily[name].mean())
            std[j] = float(train_daily[name].std(ddof=0))
    y_mean = float(seq["y_delta"][slices["train"]].mean())
    y_std = float(seq["y_delta"][slices["train"]].std(ddof=0))

    X_scaled = (seq["X_raw"] - mean) / std
    y_scaled = (seq["y_delta"] - y_mean) / y_std

    splits = {}
    for name, sl in slices.items():
        splits[name] = {
            "X": X_scaled[sl],
            "y": y_scaled[sl],
            "y_delta": seq["y_delta"][sl],
            "target_dates": seq["target_dates"][sl],
            "last_tmax": seq["last_tmax"][sl],
            "actual_tmax": seq["actual_tmax"][sl],
        }

    def d(ts) -> str:
        return str(pd.Timestamp(ts).date())

    meta = {
        "window_days": WINDOW,
        "features": FEATURES,
        "scaled_features": SCALED_FEATURES,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "target": "delta_tmax_c = tmax[target] - tmax[last input day]",
        "target_mean": y_mean,
        "target_std": y_std,
        "scaler_fit": "train period only",
        "split_rule": "chronological by target date, approx 70/15/15, identical for both models",
        "cleaning": clean_report,
        "splits": {
            name: {
                "n_sequences": int(len(splits[name]["y"])),
                "target_date_min": d(splits[name]["target_dates"][0]),
                "target_date_max": d(splits[name]["target_dates"][-1]),
            }
            for name in slices
        },
        "train_daily_rows_for_scaler": int(len(train_daily)),
        "train_daily_date_max": d(train_daily["date"].iloc[-1]),
    }
    return {"df": df, "splits": splits, "meta": meta}


def main() -> None:
    result = prepare()
    df, meta = result["df"], result["meta"]
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = df[["date", "tmax_c", "tmin_c", "precipitation_mm", "wind_max_kmh",
                "precip_log1p", "doy_sin", "doy_cos"]].copy()
    clean["date"] = clean["date"].dt.date
    clean.to_csv(out_dir / "lahore_weather_clean.csv", index=False)

    # Per-split target lists so the exact split is inspectable without code.
    for name, split in result["splits"].items():
        pd.DataFrame({
            "target_date": pd.to_datetime(split["target_dates"]).date,
            "last_input_tmax_c": split["last_tmax"],
            "actual_tmax_c": split["actual_tmax"],
            "delta_c": split["y_delta"],
        }).to_csv(out_dir / f"{name}_targets.csv", index=False)

    (out_dir / "splits.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

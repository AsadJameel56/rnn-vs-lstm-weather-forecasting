"""Collect daily Lahore weather data from the Open-Meteo Historical Weather API.

This is the project's self-collection step: the dataset in ``data/raw/`` was
gathered by running this script (scripted collection from a public API, not
manual sensor readings). No API key is required.

Source: Open-Meteo Historical Weather API (ERA5-based archive)
Docs:   https://open-meteo.com/en/docs/historical-weather-api
Terms:  https://open-meteo.com/en/terms  (data: CC BY 4.0, attribution required)

Usage:
    python src/collect_data.py
    python src/collect_data.py --start 2020-01-01 --end 2026-11-30
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://archive-api.open-meteo.com/v1/archive"

# Lahore, Pakistan (city centre coordinates).
LATITUDE = 31.5497
LONGITUDE = 74.3436
TIMEZONE = "Asia/Karachi"
DAILY_VARIABLES = [
    "temperature_2m_max",   # daily maximum temperature at 2 m (degC)
    "temperature_2m_min",   # daily minimum temperature at 2 m (degC)
    "precipitation_sum",    # daily precipitation total (mm)
    "wind_speed_10m_max",   # daily maximum wind speed at 10 m (km/h)
]

COLUMN_NAMES = {
    "time": "date",
    "temperature_2m_max": "tmax_c",
    "temperature_2m_min": "tmin_c",
    "precipitation_sum": "precipitation_mm",
    "wind_speed_10m_max": "wind_max_kmh",
}


def fetch(start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Request daily weather for [start, end] and return (frame, metadata)."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": TIMEZONE,
    }
    response = requests.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload:
        raise RuntimeError(f"Unexpected API response: {str(payload)[:500]}")

    frame = pd.DataFrame(payload["daily"]).rename(columns=COLUMN_NAMES)
    metadata = {
        "source": "Open-Meteo Historical Weather API (archive, ERA5-based)",
        "api_url": API_URL,
        "request_url": response.url,
        "query_parameters": params,
        "retrieval_date": date.today().isoformat(),
        "requested_start_date": start,
        "requested_end_date": end,
        "returned_start_date": str(frame["date"].min()),
        "returned_end_date": str(frame["date"].max()),
        "returned_rows": int(len(frame)),
        "api_latitude": payload.get("latitude"),
        "api_longitude": payload.get("longitude"),
        "api_timezone": payload.get("timezone"),
        "daily_units": payload.get("daily_units", {}),
        "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
        "collection_method": (
            "Scripted collection: this script queried the public Open-Meteo "
            "archive API for Lahore coordinates and saved the response as CSV. "
            "These are reanalysis/model-based archive values, not readings from "
            "a personal weather station."
        ),
    }
    return frame, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument(
        "--out", default=str(ROOT / "data" / "raw" / "lahore_weather_raw.csv")
    )
    args = parser.parse_args()

    frame, metadata = fetch(args.start, args.end)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    meta_path = out_path.parent / "collection_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {len(frame)} rows -> {out_path}")
    print(f"Date range returned: {metadata['returned_start_date']} .. "
          f"{metadata['returned_end_date']}")
    print(f"Metadata -> {meta_path}")
    print("Missing values per column:")
    print(frame.isna().sum().to_string())


if __name__ == "__main__":
    main()

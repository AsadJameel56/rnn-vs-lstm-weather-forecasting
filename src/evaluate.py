"""Evaluate saved RNN/LSTM weights on the held-out test set.

Produces:
- results/metrics.json            (MAE / RMSE / R2 for RNN, LSTM, persistence;
                                   seasonal and large-change error breakdowns)
- results/example_predictions.csv (12 evenly spaced test days)
- results/test_predictions.png    (actual vs predicted over the test year)
- models/weights.json             (weights + scaler exported for the web demo)
- demo/model_data.js              (same export + preset real test examples,
                                   loaded by demo/index.html)

Usage: python src/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import LSTM, VanillaRNN, load_weights  # noqa: E402
from prepare_data import FEATURES, WINDOW, prepare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_models(metadata: dict) -> dict:
    models = {}
    for cls in (VanillaRNN, LSTM):
        model = cls(input_dim=len(FEATURES), hidden_dim=metadata["hidden_dim"],
                    rng=np.random.default_rng(0))
        load_weights(model, ROOT / "models" / f"{model.name}_weights.npz")
        models[model.name] = model
    return models


def predict_tmax(model, split: dict, metadata: dict) -> np.ndarray:
    delta = model.predict(split["X"]) * metadata["target_std"] + metadata["target_mean"]
    return split["last_tmax"] + delta


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "mae_c": float(np.mean(np.abs(err))),
        "rmse_c": float(np.sqrt(np.mean(err ** 2))),
        "r2": 1.0 - ss_res / ss_tot,
        "bias_c": float(np.mean(err)),
    }


def season_of(month: int) -> str:
    return {12: "Winter (Dec-Feb)", 1: "Winter (Dec-Feb)", 2: "Winter (Dec-Feb)",
            3: "Spring (Mar-May)", 4: "Spring (Mar-May)", 5: "Spring (Mar-May)",
            6: "Summer/monsoon (Jun-Sep)", 7: "Summer/monsoon (Jun-Sep)",
            8: "Summer/monsoon (Jun-Sep)", 9: "Summer/monsoon (Jun-Sep)",
            10: "Autumn (Oct-Nov)", 11: "Autumn (Oct-Nov)"}[month]


def main() -> None:
    metadata = json.loads((ROOT / "models" / "metadata.json").read_text())
    prepared = prepare()
    splits, df = prepared["splits"], prepared["df"]
    models = load_models(metadata)

    preds = {name: {split: predict_tmax(model, splits[split], metadata)
                    for split in ("train", "val", "test")}
             for name, model in models.items()}
    persistence = {split: splits[split]["last_tmax"] for split in splits}

    result = {"test": {}, "val": {}, "train": {}}
    for split in ("train", "val", "test"):
        actual = splits[split]["actual_tmax"]
        for name in ("rnn", "lstm"):
            result[split][name] = metrics(actual, preds[name][split])
        result[split]["persistence"] = metrics(actual, persistence[split])

    # ---- Breakdowns on the test set (computed, not asserted) ----
    test = splits["test"]
    dates = pd.to_datetime(test["target_dates"])
    actual = test["actual_tmax"]
    abs_change = np.abs(test["y_delta"])
    breakdown = {"by_season": {}, "by_actual_change": {}}
    seasons = np.array([season_of(m) for m in dates.month])
    for season in ["Winter (Dec-Feb)", "Spring (Mar-May)",
                   "Summer/monsoon (Jun-Sep)", "Autumn (Oct-Nov)"]:
        mask = seasons == season
        if mask.sum() == 0:
            continue
        breakdown["by_season"][season] = {
            "n_days": int(mask.sum()),
            **{name: float(np.mean(np.abs(preds[name]["test"][mask] - actual[mask])))
               for name in ("rnn", "lstm")},
            "persistence": float(np.mean(np.abs(persistence["test"][mask] - actual[mask]))),
        }
    for label, mask in [("small change |delta| < 1 C", abs_change < 1),
                        ("moderate change 1-3 C", (abs_change >= 1) & (abs_change < 3)),
                        ("large change |delta| >= 3 C", abs_change >= 3)]:
        breakdown["by_actual_change"][label] = {
            "n_days": int(mask.sum()),
            **{name: float(np.mean(np.abs(preds[name]["test"][mask] - actual[mask])))
               for name in ("rnn", "lstm")},
            "persistence": float(np.mean(np.abs(persistence["test"][mask] - actual[mask]))),
        }
    # Direction accuracy: did the model predict the correct sign of change?
    for name in ("rnn", "lstm"):
        pred_delta = preds[name]["test"] - test["last_tmax"]
        mask = np.abs(test["y_delta"]) >= 0.5
        breakdown[f"{name}_direction_accuracy_|delta|>=0.5C"] = float(
            np.mean(np.sign(pred_delta[mask]) == np.sign(test["y_delta"][mask])))
    result["test_breakdown_mae_c"] = breakdown
    result["test_period"] = {
        "target_date_min": str(dates.min().date()),
        "target_date_max": str(dates.max().date()),
        "n_days": int(len(actual)),
    }

    (ROOT / "results" / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")

    # ---- Example predictions: 12 evenly spaced test days ----
    idx = np.linspace(0, len(actual) - 1, 12).round().astype(int)
    examples = pd.DataFrame({
        "target_date": dates[idx].date,
        "previous_day_tmax_c": test["last_tmax"][idx].round(2),
        "actual_tmax_c": actual[idx].round(2),
        "rnn_pred_c": preds["rnn"]["test"][idx].round(2),
        "lstm_pred_c": preds["lstm"]["test"][idx].round(2),
        "persistence_pred_c": persistence["test"][idx].round(2),
        "rnn_abs_error_c": np.abs(preds["rnn"]["test"][idx] - actual[idx]).round(2),
        "lstm_abs_error_c": np.abs(preds["lstm"]["test"][idx] - actual[idx]).round(2),
    })
    examples.to_csv(ROOT / "results" / "example_predictions.csv", index=False)

    # ---- Plot: actual vs predicted across the test year ----
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(dates, actual, color="black", lw=1.2, label="Actual")
    axes[0].plot(dates, preds["rnn"]["test"], color="#d62728", lw=0.9, alpha=0.8,
                 label=f"RNN (MAE {result['test']['rnn']['mae_c']:.2f} C)")
    axes[0].plot(dates, preds["lstm"]["test"], color="#1f77b4", lw=0.9, alpha=0.8,
                 label=f"LSTM (MAE {result['test']['lstm']['mae_c']:.2f} C)")
    axes[0].set_ylabel("Next-day max temperature (degC)")
    axes[0].set_title("Lahore next-day tmax: actual vs RNN vs LSTM (held-out test year)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(dates, np.abs(preds["rnn"]["test"] - actual),
                 color="#d62728", lw=0.8, label="RNN |error|")
    axes[1].plot(dates, np.abs(preds["lstm"]["test"] - actual),
                 color="#1f77b4", lw=0.8, label="LSTM |error|")
    axes[1].set_ylabel("|error| (degC)")
    axes[1].set_xlabel("Target date")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "test_predictions.png", dpi=200)
    plt.close(fig)

    # ---- Export weights + preset examples for the web demo ----
    export = {
        "window_days": WINDOW,
        "features": FEATURES,
        "feature_mean": metadata["feature_mean"],
        "feature_std": metadata["feature_std"],
        "target_mean": metadata["target_mean"],
        "target_std": metadata["target_std"],
        "hidden_dim": metadata["hidden_dim"],
        "metrics_test": result["test"],
        "test_period": result["test_period"],
        "weights": {name: {k: v.tolist() for k, v in model.params.items()}
                    for name, model in models.items()},
    }
    (ROOT / "models" / "weights.json").write_text(json.dumps(export) + "\n")

    # Presets: 6 real test windows spread across the year + the largest
    # temperature-change day in the test set (a hard case).
    preset_idx = list(np.linspace(0, len(actual) - 1, 6).round().astype(int))
    hardest = int(np.argmax(abs_change))
    if hardest not in preset_idx:
        preset_idx.append(hardest)
    df_dates = df["date"].to_numpy()
    presets = []
    for i in preset_idx:
        target_date = dates[i]
        pos = int(np.where(df_dates == np.datetime64(target_date))[0][0])
        window = df.iloc[pos - WINDOW:pos]
        presets.append({
            "target_date": str(target_date.date()),
            "actual_tmax_c": float(actual[i]),
            "python_rnn_pred_c": float(preds["rnn"]["test"][i]),
            "python_lstm_pred_c": float(preds["lstm"]["test"][i]),
            "days": [{
                "date": str(pd.Timestamp(r.date).date()),
                "doy": int(pd.Timestamp(r.date).dayofyear),
                "tmax_c": float(r.tmax_c),
                "tmin_c": float(r.tmin_c),
                "precipitation_mm": float(r.precipitation_mm),
                "wind_max_kmh": float(r.wind_max_kmh),
            } for r in window.itertuples()],
        })
    demo_data = dict(export)
    demo_data["presets"] = presets
    (ROOT / "demo" / "model_data.js").write_text(
        "window.MODEL_DATA = " + json.dumps(demo_data) + ";\n")

    for split in ("val", "test"):
        print(split.upper())
        for name in ("rnn", "lstm", "persistence"):
            m = result[split][name]
            print(f"  {name:11s} MAE={m['mae_c']:.3f} C  RMSE={m['rmse_c']:.3f} C  "
                  f"R2={m['r2']:.4f}  bias={m['bias_c']:+.3f} C")
    print("Wrote metrics.json, example_predictions.csv, test_predictions.png,")
    print("models/weights.json and demo/model_data.js")


if __name__ == "__main__":
    main()

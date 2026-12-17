"""Train the from-scratch RNN and LSTM on identical chronological splits.

Fair-comparison setup (identical for both models):
- same train/validation/test sequences (see prepare_data.py),
- same hidden size, batch size, learning rate, epoch cap and seed,
- same mini-batch order (the shuffle RNG is re-seeded per model; shuffling
  happens only among training sequences, never across time periods),
- early stopping on validation MSE with best-checkpoint restore.

Outputs: models/rnn_weights.npz, models/lstm_weights.npz,
models/metadata.json, results/training_history.json,
results/training_curves.png

Usage: python src/train.py
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (LSTM, Adam, VanillaRNN, clip_grads, count_parameters,  # noqa: E402
                    mse_loss_and_grad, save_weights)
from prepare_data import prepare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
HIDDEN_DIM = 32
BATCH_SIZE = 32
LEARNING_RATE = 0.003
MAX_EPOCHS = 200
PATIENCE = 25          # early-stopping patience (epochs without val improvement)
CLIP_NORM = 1.0        # global-norm gradient clipping


def mae_celsius(model, split: dict, y_mean: float, y_std: float) -> float:
    pred_delta = model.predict(split["X"]) * y_std + y_mean
    pred_tmax = split["last_tmax"] + pred_delta
    return float(np.mean(np.abs(pred_tmax - split["actual_tmax"])))


def train_one(model_cls, splits: dict, meta: dict) -> tuple[object, dict]:
    rng_init = np.random.default_rng(SEED)
    rng_shuffle = np.random.default_rng(SEED)  # same batch order for both models
    input_dim = splits["train"]["X"].shape[2]
    model = model_cls(input_dim=input_dim, hidden_dim=HIDDEN_DIM, rng=rng_init)
    optimiser = Adam(model.params, lr=LEARNING_RATE)

    X_train, y_train = splits["train"]["X"], splits["train"]["y"]
    X_val, y_val = splits["val"]["X"], splits["val"]["y"]
    n_train = len(y_train)

    history = {"train_mse": [], "val_mse": [], "val_mae_c": []}
    best_val, best_epoch, best_params = np.inf, -1, None
    epochs_without_improvement = 0
    start = time.time()

    for epoch in range(MAX_EPOCHS):
        order = rng_shuffle.permutation(n_train)
        epoch_loss, seen = 0.0, 0
        for i in range(0, n_train, BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            loss, grads = mse_loss_and_grad(model, X_train[idx], y_train[idx])
            clip_grads(grads, CLIP_NORM)
            optimiser.step(model.params, grads)
            epoch_loss += loss * len(idx)
            seen += len(idx)
        train_mse = epoch_loss / seen
        val_pred = model.predict(X_val)
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["val_mae_c"].append(
            mae_celsius(model, splits["val"], meta["target_mean"], meta["target_std"]))

        if val_mse < best_val - 1e-6:
            best_val, best_epoch = val_mse, epoch
            best_params = copy.deepcopy(model.params)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.params = best_params  # restore best-validation checkpoint
    info = {
        "model": model.name,
        "parameters": count_parameters(model),
        "epochs_run": len(history["train_mse"]),
        "best_epoch": best_epoch + 1,
        "best_val_mse_standardised": best_val,
        "best_val_mae_c": history["val_mae_c"][best_epoch],
        "final_train_mse_standardised": history["train_mse"][best_epoch],
        "training_seconds": round(time.time() - start, 1),
        "history": history,
    }
    print(f"{model.name.upper():4s} params={info['parameters']:6d} "
          f"epochs={info['epochs_run']:3d} best_epoch={info['best_epoch']:3d} "
          f"best val MAE={info['best_val_mae_c']:.3f} C "
          f"({info['training_seconds']}s)")
    return model, info


def plot_curves(histories: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=False)
    for name, info in histories.items():
        h = info["history"]
        epochs = range(1, len(h["train_mse"]) + 1)
        label = name.upper()
        axes[0].plot(epochs, h["train_mse"], label=f"{label} train")
        axes[0].plot(epochs, h["val_mse"], "--", label=f"{label} validation")
        axes[0].axvline(info["best_epoch"], color="grey", lw=0.8, ls=":")
        axes[1].plot(epochs, h["val_mae_c"], label=f"{label} validation MAE")
        axes[1].axvline(info["best_epoch"], color="grey", lw=0.8, ls=":")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (standardised delta target)")
    axes[0].set_title("Training / validation loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation MAE (degC)")
    axes[1].set_title("Validation MAE (dotted line = selected checkpoint)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    prepared = prepare()
    splits, meta = prepared["splits"], prepared["meta"]

    models, histories = {}, {}
    for cls in (VanillaRNN, LSTM):
        model, info = train_one(cls, splits, meta)
        models[model.name] = model
        histories[model.name] = info
        save_weights(model, ROOT / "models" / f"{model.name}_weights.npz")

    metadata = {
        "task": "Predict next-day maximum temperature (degC) in Lahore from previous 14 days",
        "seed": SEED,
        "hidden_dim": HIDDEN_DIM,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimiser": "Adam (hand-implemented), beta1=0.9, beta2=0.999",
        "gradient_clipping_global_norm": CLIP_NORM,
        "max_epochs": MAX_EPOCHS,
        "early_stopping": f"patience {PATIENCE} on validation MSE, best checkpoint restored",
        "window_days": meta["window_days"],
        "features": meta["features"],
        "feature_mean": meta["feature_mean"],
        "feature_std": meta["feature_std"],
        "target_mean": meta["target_mean"],
        "target_std": meta["target_std"],
        "splits": meta["splits"],
        "models": {k: {kk: vv for kk, vv in v.items() if kk != "history"}
                   for k, v in histories.items()},
    }
    (ROOT / "models" / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (ROOT / "results" / "training_history.json").write_text(
        json.dumps(histories, indent=2) + "\n")
    plot_curves(histories, ROOT / "results" / "training_curves.png")
    print("Saved weights, metadata, history and training curves.")


if __name__ == "__main__":
    main()

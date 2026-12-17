# RNN vs LSTM — Lahore Next-Day Temperature Forecasting

A basic RNN and an LSTM, both implemented **from scratch in NumPy**, trained to predict
tomorrow's maximum temperature in Lahore from the previous 14 days of weather, and compared
fairly on the same held-out test year.

**Student:** Asad Jameel · **Roll No:** SU92-BSCSM-F23-722 · **Section:** 7B ·
**Course:** Deep Learning (CAI601310), Superior University Lahore ·
**Instructor:** Dr. Munir Ahmad *(verify name/spelling before submission)*

> **Headline result:** On the held-out test year (2025-11-19 to 2026-11-30, 377 days), the LSTM achieved the lower MAE: 1.339 °C vs 1.428 °C for the RNN (a difference of 0.089 °C). The LSTM also beat the persistence baseline (1.403 °C) by 4.6%, while the RNN finished slightly behind persistence on this test year despite beating it on validation — an honest reminder that persistence is a strong baseline for next-day temperature.

## 1. Project Overview

Sequence models are designed for data where order matters. This project applies two classic
sequence architectures — a vanilla recurrent neural network (RNN) and a long short-term
memory network (LSTM) — to a real time-series forecasting problem: given the last 14 days
of Lahore weather (maximum/minimum temperature, precipitation, wind, seasonality), predict
the next day's maximum temperature in °C. The dataset was collected by a script written for
this project, both models were trained from scratch on identical chronological
train/validation/test splits, and they are compared on the same held-out test set using MAE
(primary metric, in °C), RMSE and R², with a persistence baseline ("tomorrow = today") for
context. A static web demo runs the actual trained weights live in the browser.

## 2. Technologies

- **Python 3** with **NumPy** (models, BPTT, Adam — all hand-implemented), **pandas**
  (data handling), **matplotlib** (plots), **requests** (data collection).
  No TensorFlow/PyTorch/Keras.
- **Open-Meteo Historical Weather API** for dataset collection (no API key).
- **HTML/CSS/JavaScript** (no libraries, no CDN) for the Vercel demo; the JavaScript
  re-implements RNN/LSTM inference using the exported weights.
- **GitHub** (source, dataset, weights), **Vercel** (live demo).

### How to Run / Reproduce

```bash
pip install -r requirements.txt

python src/collect_data.py     # 1. collect dataset from Open-Meteo -> data/raw/
python src/prepare_data.py     # 2. clean + chronological splits   -> data/processed/
python tests/test_gradient_check.py   # verify hand-written BPTT gradients
python src/train.py            # 3. train RNN + LSTM               -> models/*.npz, results/training_curves.png
python src/evaluate.py         # 4. test metrics, plots, demo export -> results/, demo/model_data.js
python src/predict.py --ending 2026-11-30   # predict with saved weights
```

To view the demo locally, open `demo/index.html` in a browser (or serve the `demo/` folder
with any static server). Training is deterministic (seed 42) and takes well
under a minute on a normal laptop; re-running the steps above reproduces the reported
metrics. Note: re-running `collect_data.py` queries the live API, so if Open-Meteo revises
archive values in future, numbers could shift slightly — the committed CSV is the exact
dataset used for the reported results.

## 3. Dataset

The dataset was **collected by script** for this project (not downloaded as a
ready-made Kaggle file, and not manual sensor readings): `src/collect_data.py` queries the
[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
(ERA5-based archive, no API key required) for Lahore and saves the response as CSV.

- **Query:** latitude 31.5497, longitude 74.3436 (Lahore; the API snapped this to its grid
  point 31.528997, 74.38995), timezone `Asia/Karachi`,
  daily variables `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum`,
  `wind_speed_10m_max`, from 2020-01-01 to 2026-11-30.
- **Retrieved:** 2026-12-17; the API returned the full requested range:
  **2526 daily rows, 2020-01-01 to
  2026-11-30**, with **0 missing values** in every column, 0 duplicate
  dates and 0 missing calendar days (verified in `src/prepare_data.py`; the cleaning code
  still handles gaps/duplicates defensively — short temperature/wind gaps would be linearly
  interpolated and missing precipitation treated as 0 mm).
- **Raw data:** `data/raw/lahore_weather_raw.csv`; full query parameters and retrieval
  metadata in `data/raw/collection_metadata.json`. Cleaned data:
  `data/processed/lahore_weather_clean.csv`.
- **Attribution/terms:** Weather data by [Open-Meteo.com](https://open-meteo.com/) under
  CC BY 4.0. Values are reanalysis/archive estimates for the grid cell, not readings from a
  personal weather station in Lahore.

**Features (per day, 6 inputs):** maximum temperature, minimum temperature,
`log1p(precipitation)` (log transform because rainfall is heavily right-skewed: most days
0 mm, maximum 93.9 mm in this dataset), maximum wind speed, and sine/cosine of day-of-year
(seasonality). The four weather features are standardised using **training-period statistics
only**; sine/cosine already lie in [-1, 1] and are left unscaled.

**Target:** the change in maximum temperature from the last input day to the target day
(`delta = tmax[t+1] - tmax[t]`); the reported forecast is `tmax[t] + predicted delta`.
This makes the persistence baseline exactly "delta = 0" and lets the network learn a
correction to today's temperature.

**Chronological split (identical for both models, by target date, approx. 70/15/15):**

| Split | Sequences | Target dates |
|---|---|---|
| Train | 1758 | 2020-01-15 to 2024-11-06 |
| Validation | 377 | 2024-11-07 to 2025-11-18 |
| Test | 377 | 2025-11-19 to 2026-11-30 |

Each sequence uses the 14 days strictly before its target day, so no future information is
used. A validation/test window may include input days from the previous period — that is
past information only. Mini-batch order is shuffled **within the training set only**;
sequences are never shuffled across time periods. Exact split membership is listed in
`data/processed/train_targets.csv`, `val_targets.csv` and `test_targets.csv`.

## 4. Models — RNN and LSTM

Both models are implemented **from scratch in NumPy** in `src/models.py` — forward pass,
backpropagation through time (BPTT), Adam optimiser and gradient clipping are all
hand-written; no TensorFlow/PyTorch/Keras is used. Correctness of the hand-written
gradients was verified with a numerical gradient check on a tiny configuration
(3 inputs, 4 hidden units, sequence length 5): maximum relative error
**4.8e-10 (RNN)** and **2.7e-07 (LSTM)** — see `tests/test_gradient_check.py`.

**Vanilla RNN** (tanh recurrence):

```
h_t = tanh(x_t·W_xh + h_(t-1)·W_hh + b_h)
y   = h_T·W_hy + b_y
```

**LSTM** (input/forget/output gates + cell state; forget-gate bias initialised to 1):

```
i_t = sigmoid(x_t·W_xi + h_(t-1)·W_hi + b_i)
f_t = sigmoid(x_t·W_xf + h_(t-1)·W_hf + b_f)
g_t = tanh   (x_t·W_xg + h_(t-1)·W_hg + b_g)
o_t = sigmoid(x_t·W_xo + h_(t-1)·W_ho + b_o)
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
y   = h_T·W_hy + b_y
```

| | RNN | LSTM |
|---|---|---|
| Input | 14 days × 6 features | 14 days × 6 features |
| Hidden units | 32 | 32 |
| Trainable parameters | 1,281 | 5,025 |
| Output | standardised delta tmax (linear) | standardised delta tmax (linear) |
| Weights file | `models/rnn_weights.npz` | `models/lstm_weights.npz` |

**Training (identical budget for both):** MSE loss on the standardised delta target,
hand-implemented Adam (lr 0.003, β1=0.9, β2=0.999), batch size
32, global-norm gradient clipping at 1.0,
fixed seed 42, maximum 200 epochs with early stopping
(patience 25 on validation MSE) and best-checkpoint restore. The RNN's best checkpoint was
epoch 11 (validation MAE 1.267 °C);
the LSTM's was epoch 12 (validation MAE
1.251 °C).

## 5. Test Results

On the held-out test year (2025-11-19 to 2026-11-30, 377 days), the LSTM achieved the lower MAE: 1.339 °C vs 1.428 °C for the RNN (a difference of 0.089 °C). The LSTM also beat the persistence baseline (1.403 °C) by 4.6%, while the RNN finished slightly behind persistence on this test year despite beating it on validation — an honest reminder that persistence is a strong baseline for next-day temperature. Validation MAE was 1.267 °C (RNN) and
1.251 °C (LSTM), close to the test figures, which suggests neither
model is badly overfitted to its training period.

| Model | Test MAE (°C) | Test RMSE (°C) | Test R² | Bias (°C) |
|---|---|---|---|---|
| **LSTM** | **1.339** | 1.899 | 0.9297 | -0.069 |
| **RNN** | **1.428** | 1.985 | 0.9233 | -0.048 |
| Persistence baseline (tomorrow = today) | 1.403 | 2.009 | 0.9214 | +0.005 |

![Training curves](results/training_curves.png)

![Actual vs predicted on the test year](results/test_predictions.png)

**Example predictions** (12 evenly spaced test days; full set in
`results/example_predictions.csv`):

| Target date | Actual (°C) | RNN (°C) | LSTM (°C) | Persistence (°C) | RNN abs. error | LSTM abs. error |
|---|---|---|---|---|---|---|
| 2025-11-19 | 24.4 | 24.3 | 23.9 | 24.2 | 0.07 | 0.55 |
| 2025-12-23 | 21.2 | 19.5 | 19.4 | 19.5 | 1.69 | 1.77 |
| 2026-01-26 | 17.4 | 18.4 | 17.8 | 17.2 | 0.98 | 0.44 |
| 2026-03-02 | 30.4 | 28.7 | 29.4 | 30.1 | 1.68 | 1.00 |
| 2026-04-05 | 27.2 | 27.8 | 28.7 | 27.6 | 0.63 | 1.48 |
| 2026-05-09 | 37.1 | 35.0 | 34.9 | 34.2 | 2.08 | 2.20 |
| 2026-06-12 | 33.6 | 41.1 | 40.3 | 42.6 | 7.54 | 6.74 |
| 2026-07-16 | 36.0 | 34.6 | 35.0 | 34.8 | 1.35 | 0.97 |
| 2026-08-19 | 32.7 | 35.3 | 35.1 | 35.2 | 2.61 | 2.40 |
| 2026-09-23 | 34.3 | 33.8 | 34.0 | 34.0 | 0.47 | 0.34 |
| 2026-10-27 | 28.7 | 27.4 | 27.5 | 27.8 | 1.30 | 1.18 |
| 2026-11-30 | 22.5 | 22.9 | 22.6 | 23.0 | 0.41 | 0.05 |

**Where each model did well / struggled** (test MAE in °C, computed from the test set):

By season:

| Season | Days | RNN | LSTM | Persistence |
|---|---|---|---|---|
| Winter (Dec-Feb) | 90 | 1.15 | 1.07 | 1.02 |
| Spring (Mar-May) | 92 | 2.21 | 2.06 | 2.12 |
| Summer/monsoon (Jun-Sep) | 122 | 1.49 | 1.37 | 1.56 |
| Autumn (Oct-Nov) | 73 | 0.68 | 0.71 | 0.73 |

By size of the actual day-to-day change:

| Actual change | Days | RNN | LSTM | Persistence |
|---|---|---|---|---|
| small change |delta| < 1 C | 192 | 0.68 | 0.61 | 0.46 |
| moderate change 1-3 C | 145 | 1.66 | 1.52 | 1.78 |
| large change |delta| >= 3 C | 40 | 4.17 | 4.18 | 4.57 |

- Both models struggle most on **large-change days** (|Δ| ≥ 3 °C, 40 test
  days): MAE rises to 4.17 °C (RNN) and 4.18 °C (LSTM), versus
  0.68 / 0.61 °C on small-change days. Sudden fronts and rain
  events are only partly predictable from the previous 14 days alone.
- Seasonally, the RNN was weakest in Spring (Mar-May) (MAE 2.21 °C)
  and strongest in Autumn (Oct-Nov) (0.68 °C); the LSTM was
  weakest in Spring (Mar-May) (2.06 °C) and strongest
  in Autumn (Oct-Nov) (0.71 °C).
- Direction accuracy (correct sign of change, on days with |Δ| ≥ 0.5 °C): RNN
  55.6%, LSTM
  62.7%.
- On **small-change days** persistence is actually best (0.46 °C vs
  0.61 LSTM / 0.68 RNN): both networks predict some change even
  when tomorrow is almost identical to today. Their advantage comes on moderate- and
  large-change days, where they move in the right direction more often — direction accuracy
  62.7% (LSTM) vs
  55.6% (RNN).
- The LSTM's overall advantage is 0.089 °C of MAE — real but modest, which is
  expected for a 14-day window: most of the usable signal is recent temperature level and
  trend, and the LSTM's gated cell state helps it retain that trend slightly better than the
  vanilla RNN, whose single hidden state is overwritten every step. On the hardest
  large-change days the two models are essentially tied (4.17 vs
  4.18 °C), so the LSTM's edge is in everyday trend-following, not in
  predicting sudden fronts.

## 6. Project Files

```
.
├── README.md                  # this file
├── SUBMISSION_CHECKLIST.md    # assignment requirements -> artifacts, link slots
├── linkedin_post_draft.md     # draft LinkedIn post (placeholders to fill)
├── requirements.txt
├── src/
│   ├── collect_data.py        # dataset collection from Open-Meteo API
│   ├── prepare_data.py        # cleaning, features, chronological splits, scaler
│   ├── models.py              # RNN + LSTM from scratch (BPTT, Adam, clipping)
│   ├── train.py               # train both models, save weights + curves
│   ├── evaluate.py            # test metrics, plots, demo weight export
│   └── predict.py             # predict with saved weights
├── tests/
│   └── test_gradient_check.py # numerical gradient checks for both models
├── data/
│   ├── raw/                   # collected CSV + collection_metadata.json
│   └── processed/             # cleaned CSV, split target lists, splits.json
├── models/
│   ├── rnn_weights.npz        # trained RNN weights
│   ├── lstm_weights.npz       # trained LSTM weights
│   ├── weights.json           # weights + scaler exported for the web demo
│   └── metadata.json          # config, split dates, scaler, training summary
├── results/
│   ├── metrics.json           # train/val/test metrics + error breakdowns
│   ├── training_history.json  # per-epoch losses
│   ├── training_curves.png
│   ├── test_predictions.png
│   ├── example_predictions.csv
│   └── linkedin_project_image.png
├── demo/                      # Vercel-ready static site (live JS inference)
│   ├── index.html
│   ├── app.js
│   ├── styles.css
│   ├── model_data.js          # exported weights + preset test examples
│   └── vercel.json
├── report/
│   ├── report.pdf
│   └── report.md              # editable source
└── presentation/
    ├── slides.pdf
    └── narration_script.md    # slide-by-slide script to record
```

## 7. Limitations

- Weather values are Open-Meteo/ERA5 archive estimates for a grid cell near Lahore, not
  station observations; small differences from official Lahore station readings are possible.
- Only past weather is used — no numerical weather prediction (NWP) forecast fields,
  pressure, humidity or upper-air data — so the models cannot anticipate fronts that have
  not yet affected Lahore. This caps accuracy, especially on large-change days.
- A single city, a single target variable and one fixed 14-day window are studied; results
  may not transfer to other cities, horizons or variables.
- Both models are small (32 hidden units) and trained once with a fixed
  seed; the 0.089 °C MAE gap should be read as "small advantage", not proof that
  LSTMs always beat RNNs on this task. Averaging over seeds would strengthen the comparison.
- The test set is one year (2025-11-19 to
  2026-11-30); an unusual year could shift the metrics.

## 8. Project Links

> ⚠️ Replace every placeholder below with the real public URL before LMS submission —
> no placeholders may remain (this was the one gap in the Part A README).

- **GitHub Repository:** https://github.com/AsadJameel56/rnn-vs-lstm-weather-forecasting
- **Live Demo (Vercel):** [ADD VERCEL DEMO URL]
- **Presentation Video (YouTube):** [ADD YOUTUBE VIDEO URL]
- **Project Report:** [ADD REPORT LINK — e.g. report/report.pdf in this repo]

## Attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), collected
2026-12-17 with `src/collect_data.py`.

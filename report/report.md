# RNN vs LSTM for Next-Day Temperature Forecasting in Lahore

**Student:** Asad Jameel
**Roll No:** SU92-BSCSM-F23-722
**Section:** 7B
**Course:** Deep Learning (CAI601310)
**Institution:** Superior University Lahore
**Instructor:** Dr. Munir Ahmad *(verify name/spelling before submission)*
**Date:** 17 December 2026

## Abstract

This project compares a basic recurrent neural network (RNN) and a long short-term memory
network (LSTM) on a sequence forecasting task: predicting the next day's maximum
temperature (°C) in Lahore from the previous 14 days of weather. The dataset was collected
by a script written for this project from the Open-Meteo Historical Weather API
(2526 daily records, 2020-01-01 to
2026-11-30). Both models were implemented from scratch in NumPy —
including backpropagation through time, the Adam optimiser and gradient clipping — and
trained on identical chronological train/validation/test splits. On the held-out test year (2025-11-19 to 2026-11-30, 377 days), the LSTM achieved the lower MAE: 1.339 °C vs 1.428 °C for the RNN (a difference of 0.089 °C). The LSTM also beat the persistence baseline (1.403 °C) by 4.6%, while the RNN finished slightly behind persistence on this test year despite beating it on validation — an honest reminder that persistence is a strong baseline for next-day temperature. Error
breakdowns show both models struggle most in spring and on days with large temperature
changes, while the LSTM's advantage comes from better trend-following on ordinary days.

## 1. Problem Statement

Weather is a natural sequence problem: tomorrow's temperature depends on the pattern of
recent days, not just on today. The task is: **given 14 consecutive days of Lahore weather,
predict the maximum temperature on day 15.** This is a regression problem, so models are
compared primarily by mean absolute error (MAE) in °C on a held-out future test period,
with RMSE and R² as secondary metrics and a persistence baseline ("tomorrow's maximum
equals today's") for context. Persistence is a deliberately strong baseline for next-day
temperature, so beating it is a meaningful test.

## 2. Dataset Collection and Preparation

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

**Dataset / training challenges encountered:**

- **Avoiding leakage** was the main design risk. Random shuffling of sequences (standard
  for image classification) would let the model train on days after some test days, so the
  split is strictly chronological and scaler statistics come from the training period only.
- **Precipitation is extremely skewed** (median 0 mm, maximum 93.9 mm), so it is
  log-transformed before standardisation; without this, a few monsoon days would dominate
  the feature scale.
- **The target is a small signal on a large seasonal cycle.** Daily maximum temperature
  ranges from 10.2 °C to 46.4 °C across the year, but the day-to-day change the model must
  predict has a standard deviation of only about 1.75 °C. Predicting
  the *change* (delta) instead of the absolute temperature, plus sine/cosine seasonality
  features, keeps the learning problem focused on the change.
- **Archive data, not station data.** Open-Meteo values are ERA5-based reanalysis estimates
  for a grid cell; they are consistent and complete (0 missing values) but may differ
  slightly from official station observations.

## 3. Model Architectures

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

The key architectural difference is memory. The vanilla RNN compresses all history into one
hidden vector that is completely overwritten at every step, so gradients through 14 steps
tend to vanish and early days in the window have little influence. The LSTM adds a cell
state with additive updates controlled by learned gates: the forget gate decides what to
keep, the input gate what to write, and the output gate what to expose. This gives
gradients a cleaner path through time and lets the network retain a temperature trend over
the full two-week window.

## 4. Training Setup and Challenges

- Identical budget for both models (same data, hidden size 32, batch size
  32, learning rate 0.003, seed 42,
  early stopping with best-checkpoint restore) so the comparison is about architecture,
  not tuning effort. Note the LSTM still has about 4× the parameters of the RNN at the same
  hidden size (5,025 vs
  1,281), which is inherent to the architecture.
- **Early stopping mattered:** validation loss bottomed out at epoch
  11 (RNN) and 12
  (LSTM) and then rose, so training for the full 200 epochs would have
  overfitted. The saved weights are the best-validation checkpoints.
- **Gradient clipping** (global norm 1.0) kept the
  hand-written BPTT stable, particularly for the RNN.
- A small validation-only sweep (learning rates 0.001–0.005, hidden sizes 16–48) gave
  validation MAE in a narrow band around 1.23–1.29 °C for both models, indicating the
  chosen configuration is reasonable and the remaining error is mostly irreducible weather
  variability rather than under-training. The test set was not used for any tuning decision.
- Hand-implementing BPTT is error-prone, so both models were verified with numerical
  gradient checks (maximum relative error 4.8e-10 RNN, 2.7e-07 LSTM) before training.

![Training curves](../results/training_curves.png)

## 5. Results

On the held-out test year (2025-11-19 to 2026-11-30, 377 days), the LSTM achieved the lower MAE: 1.339 °C vs 1.428 °C for the RNN (a difference of 0.089 °C). The LSTM also beat the persistence baseline (1.403 °C) by 4.6%, while the RNN finished slightly behind persistence on this test year despite beating it on validation — an honest reminder that persistence is a strong baseline for next-day temperature.

| Model | Test MAE (°C) | Test RMSE (°C) | Test R² | Bias (°C) |
|---|---|---|---|---|
| **LSTM** | **1.339** | 1.899 | 0.9297 | -0.069 |
| **RNN** | **1.428** | 1.985 | 0.9233 | -0.048 |
| Persistence baseline (tomorrow = today) | 1.403 | 2.009 | 0.9214 | +0.005 |

Validation MAE was 1.267 °C (RNN), 1.251 °C (LSTM)
and 1.333 °C (persistence): both models beat persistence on
validation, but on the test year only the LSTM kept that edge, while the RNN slipped
slightly behind persistence (1.428 vs 1.403 °C). Test MAE is
higher than validation MAE for every method, i.e. the test year was simply harder to
predict (it contains more large-change days).

![Actual vs predicted on the test year](../results/test_predictions.png)

**Example predictions** (12 evenly spaced test days):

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

**Error breakdown by season** (test MAE, °C):

| Season | Days | RNN | LSTM | Persistence |
|---|---|---|---|---|
| Winter (Dec-Feb) | 90 | 1.15 | 1.07 | 1.02 |
| Spring (Mar-May) | 92 | 2.21 | 2.06 | 2.12 |
| Summer/monsoon (Jun-Sep) | 122 | 1.49 | 1.37 | 1.56 |
| Autumn (Oct-Nov) | 73 | 0.68 | 0.71 | 0.73 |

**Error breakdown by size of actual change** (test MAE, °C):

| Actual change | Days | RNN | LSTM | Persistence |
|---|---|---|---|---|
| small change |delta| < 1 C | 192 | 0.68 | 0.61 | 0.46 |
| moderate change 1-3 C | 145 | 1.66 | 1.52 | 1.78 |
| large change |delta| >= 3 C | 40 | 4.17 | 4.18 | 4.57 |

## 6. Discussion: Where Each Model Did Well or Struggled

- **Overall:** the LSTM is the better forecaster here (1.339 vs
  1.428 °C MAE; RMSE 1.899 vs 1.985 °C;
  direction accuracy 62.7% vs
  55.6%). The gap is modest
  (0.089 °C) but consistent across MAE, RMSE, R² and direction accuracy.
- **Spring is the hardest season** for both models (RNN 2.21 °C,
  LSTM 2.06 °C MAE), when temperatures climb rapidly
  and western disturbances cause sharp swings; **autumn is the easiest**
  (0.68 / 0.71 °C),
  with stable, slowly cooling weather. In winter, persistence actually beat both models
  (1.02 vs 1.07
  LSTM / 1.15 RNN °C), because winter days change little.
- **Large-change days** (|Δ| ≥ 3 °C, 40 test days) dominate the error:
  MAE ≈ 4.17 °C (RNN) and 4.18 °C (LSTM) — essentially tied.
  The single hardest test day dropped from about 39.9 °C to 28.5 °C (30 May 2026); both
  models predicted ≈39.1 °C, missing by roughly 10.6 °C, because nothing in the previous
  14 days announced the front. On **small-change days** persistence wins
  (0.46 °C) because the networks predict some change even when
  tomorrow is nearly identical to today; their advantage is concentrated on moderate-change
  days (LSTM 1.52 vs persistence
  1.78 °C).
- **Interpretation:** with a 14-day window, the exploitable signal is mostly recent level
  and trend. The LSTM's gated cell state preserves that trend more faithfully than the
  RNN's overwritten hidden state, which shows up as better everyday predictions — but
  neither architecture can foresee a front that has not yet influenced Lahore's weather.
  That would require forecast (NWP) inputs, not just history.

## 7. Limitations

- Open-Meteo/ERA5 archive estimates for a grid cell, not Lahore station observations.
- History-only inputs: no pressure, humidity, upper-air or NWP forecast fields.
- One city, one variable, one horizon (next day), one fixed 14-day window.
- Small models (32 hidden units), single seed; multi-seed averaging and
  a parameter-matched RNN (larger hidden size) would make the comparison stronger.
- One test year; metrics could shift in an unusual year.

## 8. Reproduction

```bash
pip install -r requirements.txt
python src/collect_data.py            # collect dataset (Open-Meteo API)
python src/prepare_data.py            # clean + chronological splits
python tests/test_gradient_check.py   # verify BPTT gradients
python src/train.py                   # train RNN + LSTM, save weights
python src/evaluate.py                # test metrics, plots, demo export
python src/predict.py --ending 2026-11-30
```

The committed CSV in `data/raw/` is the exact dataset behind the reported numbers; the
demo in `demo/` runs the saved weights live in JavaScript (verified against Python to
within 1e-12 °C on the preset examples).

## 9. References and Attribution

- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), Historical Weather
  API: https://open-meteo.com/en/docs/historical-weather-api — retrieved
  2026-12-17.
- S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*,
  9(8):1735–1780, 1997.
- D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR*, 2015.
- I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning*, MIT Press, 2016 (Ch. 10,
  sequence modelling).

## Project Links

> Replace placeholders with real public URLs before submission.

- **GitHub Repository:** https://github.com/AsadJameel56/rnn-vs-lstm-weather-forecasting
- **Live Demo (Vercel):** [ADD VERCEL DEMO URL]
- **Presentation Video (YouTube):** [ADD YOUTUBE VIDEO URL]

"use strict";
/* Live RNN + LSTM inference in plain JavaScript.
   Weights/scaler/presets come from model_data.js (exported by src/evaluate.py
   from the same .npz weights used in Python). No external libraries. */

const D = window.MODEL_DATA;

function sigmoid(z) { return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z)))); }

function matVec(matrix, vec) { // matrix: rows x cols, vec: rows -> cols
  const cols = matrix[0].length, out = new Array(cols).fill(0);
  for (let i = 0; i < vec.length; i++)
    for (let j = 0; j < cols; j++) out[j] += vec[i] * matrix[i][j];
  return out;
}
function add(a, b) { return a.map((v, i) => v + b[i]); }

/* Convert 14 raw days into scaled feature rows, exactly as prepare_data.py. */
function featurise(days) {
  return days.map(d => {
    const raw = [
      d.tmax_c,
      d.tmin_c,
      Math.log1p(Math.max(0, d.precipitation_mm)),
      d.wind_max_kmh,
      Math.sin(2 * Math.PI * d.doy / 365.25),
      Math.cos(2 * Math.PI * d.doy / 365.25),
    ];
    return raw.map((v, j) => (v - D.feature_mean[j]) / D.feature_std[j]);
  });
}

function rnnForward(X, w) {
  let h = new Array(D.hidden_dim).fill(0);
  for (const x of X) {
    const z = add(add(matVec(w.Wxh, x), matVec(w.Whh, h)), w.bh);
    h = z.map(v => Math.tanh(v));
  }
  return matVec(w.Why, h)[0] + w.by[0];
}

function lstmForward(X, w) {
  const H = D.hidden_dim;
  let h = new Array(H).fill(0), c = new Array(H).fill(0);
  for (const x of X) {
    const z = add(add(matVec(w.Wx, x), matVec(w.Wh, h)), w.b);
    const i = z.slice(0, H).map(sigmoid);
    const f = z.slice(H, 2 * H).map(sigmoid);
    const g = z.slice(2 * H, 3 * H).map(v => Math.tanh(v));
    const o = z.slice(3 * H, 4 * H).map(sigmoid);
    c = c.map((cv, k) => f[k] * cv + i[k] * g[k]);
    h = o.map((ov, k) => ov * Math.tanh(c[k]));
  }
  return matVec(w.Why, h)[0] + w.by[0];
}

function predictBoth(days) {
  const X = featurise(days);
  const lastTmax = days[days.length - 1].tmax_c;
  const toTmax = stdDelta => lastTmax + stdDelta * D.target_std + D.target_mean;
  return {
    rnn: toTmax(rnnForward(X, D.weights.rnn)),
    lstm: toTmax(lstmForward(X, D.weights.lstm)),
    persistence: lastTmax,
  };
}

/* ---- Page wiring (skipped when loaded under Node for parity testing) ---- */
if (typeof document !== "undefined") {
  const fmt = v => v.toFixed(2);
  document.getElementById("test-period").textContent =
    `Test period ${D.test_period.target_date_min} to ${D.test_period.target_date_max} ` +
    `(${D.test_period.n_days} days, never used in training).`;

  const rows = [["LSTM", D.metrics_test.lstm], ["RNN", D.metrics_test.rnn],
                ["Persistence baseline", D.metrics_test.persistence]];
  document.querySelector("#metrics-table tbody").innerHTML = rows.map(([name, m]) =>
    `<tr><td>${name}</td><td>${fmt(m.mae_c)}</td><td>${fmt(m.rmse_c)}</td>` +
    `<td>${m.r2.toFixed(3)}</td></tr>`).join("");

  const select = document.getElementById("preset-select");
  select.innerHTML = D.presets.map((p, i) =>
    `<option value="${i}">${p.target_date} (actual ${fmt(p.actual_tmax_c)} °C)</option>`).join("");

  function render() {
    const preset = D.presets[Number(select.value)];
    const pred = predictBoth(preset.days);
    const card = (cls, label, value, err) =>
      `<div class="pred ${cls}"><div class="label">${label}</div>` +
      `<div class="value">${fmt(value)} °C</div><div class="err">${err}</div></div>`;
    document.getElementById("prediction-cards").innerHTML =
      card("actual", `Actual on ${preset.target_date}`, preset.actual_tmax_c, "observed") +
      card("rnn", "RNN prediction", pred.rnn,
           `error ${fmt(Math.abs(pred.rnn - preset.actual_tmax_c))} °C`) +
      card("lstm", "LSTM prediction", pred.lstm,
           `error ${fmt(Math.abs(pred.lstm - preset.actual_tmax_c))} °C`) +
      card("", "Persistence", pred.persistence,
           `error ${fmt(Math.abs(pred.persistence - preset.actual_tmax_c))} °C`);
    document.querySelector("#input-table tbody").innerHTML = preset.days.map(d =>
      `<tr><td>${d.date}</td><td>${fmt(d.tmax_c)}</td><td>${fmt(d.tmin_c)}</td>` +
      `<td>${fmt(d.precipitation_mm)}</td><td>${fmt(d.wind_max_kmh)}</td></tr>`).join("");
  }
  select.addEventListener("change", render);
  render();
}

if (typeof module !== "undefined") module.exports = { predictBoth };

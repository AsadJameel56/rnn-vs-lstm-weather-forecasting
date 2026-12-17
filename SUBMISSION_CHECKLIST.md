# Submission Checklist — RNN vs LSTM (5 marks)

Student: Asad Jameel · Roll No SU92-BSCSM-F23-722 · Section 7B ·
Deep Learning (CAI601310), Superior University Lahore ·
Instructor: Dr. Munir Ahmad *(verify name/spelling + LinkedIn profile before tagging)*

## Assignment requirements → where they are satisfied

| # | Requirement | Artifact / evidence | Status |
|---|---|---|---|
| 1 | Sequence problem chosen | Time-series forecasting: next-day max temperature in Lahore from previous 14 days (README §1, report §1) | ✅ Done |
| 2 | Dataset collected yourself + documented | `src/collect_data.py` queries Open-Meteo archive API; `data/raw/lahore_weather_raw.csv` (2526 rows, 2020-01-01–2026-11-30, retrieved 2026-12-17); query + cleaning documented in README §3 / report §2; `data/raw/collection_metadata.json` | ✅ Done |
| 3 | Same train/val/test splits; chronological for time series | 70/15/15 by target date: train 1758 (2020-01-15–2024-11-06), val 377, test 377 (2025-11-19–2026-11-30); `data/processed/splits.json` + split target CSVs; scaler fit on train only | ✅ Done |
| 4 | Basic RNN + LSTM trained from scratch | `src/models.py` (NumPy only: forward, BPTT, Adam, clipping hand-written); gradient checks in `tests/test_gradient_check.py` (RNN 4.8e-10, LSTM 2.7e-07 max rel. error) | ✅ Done |
| 5 | Both model weights saved | `models/rnn_weights.npz`, `models/lstm_weights.npz` (+ `models/weights.json`, `models/metadata.json`) | ✅ Done |
| 6 | Compared on same held-out test set, suited metric | MAE (primary) + RMSE + R² in `results/metrics.json`: LSTM 1.339 °C, RNN 1.428 °C, persistence 1.403 °C | ✅ Done |
| 7 | Training curves | `results/training_curves.png` (also in README/report) | ✅ Done |
| 8 | Example predictions | `results/example_predictions.csv` (12 test days), `results/test_predictions.png`, demo presets | ✅ Done |
| 9 | Where each model did well/struggled | README §5 + report §6 (season + large-change breakdowns, computed) | ✅ Done |
| 10 | Follow Part A project format | README mirrors Part A order: 1 Project Overview, 2 Technologies, 3 Dataset, 4 Models, 5 Test Results, 6 Project Files, 7 Limitations, 8 Project Links. Re-checked against the Part A repo (plant-disease-detection-dl) on 2026-12-17 | ✅ Done |
| 11 | Public GitHub repo: source + dataset/link + weights + README reproduction instructions | This folder is the repo root; dataset committed in `data/`; reproduction commands in README §2. Published 2026-12-17 under AsadJameel56, Public, 38 files: https://github.com/AsadJameel56/rnn-vs-lstm-weather-forecasting | ✅ Done |
| 12 | Working Vercel demo showing example predictions | `demo/` static site runs both models live in JS on preset real test examples (JS-vs-Python parity verified, max diff ~7e-15 °C). Deployed 2026-12-17 and verified live: https://rnn-vs-lstm-weather-forecasting.vercel.app | ✅ Done |
| 13 | Short report (dataset/training challenges, architectures, results) | `report/report.pdf` + editable `report/report.md` | ✅ Done |
| 14 | Narrated presentation on YouTube (public/unlisted) | `presentation/slides.pdf` + `presentation/narration_script.md` (~5 min, read aloud). **Record + upload** | ⏳ To record/upload |
| 15 | LinkedIn post: project image + description + project link + instructor tag | `linkedin_post_draft.md` + `results/linkedin_project_image.png` (1200×627). **Fill placeholders, tag instructor, post** | ⏳ To post |
| 16 | Submit GitHub + Vercel + report + video + LinkedIn links together in LMS | Slots below | ⏳ To submit |
| 17 | Verify instructor can open each link | Open every link in a private/incognito window (logged out) before LMS submission; GitHub repo Public, YouTube public/unlisted (not private), Vercel deployment public, LinkedIn post public | ⏳ To verify |

## Links (fill in — NO placeholders may remain anywhere, including README §8 and report)

> ⚠️ Part A lesson: the Part A README still had "[Add repository URL]" placeholders even
> though the Vercel URL existed in the repo About sidebar. For this project, fill all four
> Project Links into README §8 (and the report) with the real URLs **before** LMS submission.

- [x] Part A format re-checked against Part A repo (section order above)
- [x] GitHub repository (AsadJameel56, Public, 38 files pushed): https://github.com/AsadJameel56/rnn-vs-lstm-weather-forecasting
- [x] Vercel live demo URL: https://rnn-vs-lstm-weather-forecasting.vercel.app
- [x] Report link: https://github.com/AsadJameel56/rnn-vs-lstm-weather-forecasting/blob/main/report/report.pdf
- [ ] YouTube presentation URL (public/unlisted): ______________________
- [ ] LinkedIn post URL: ______________________
- [ ] Instructor tagged on LinkedIn (confirm correct profile): ______________________
- [ ] README §8 Project Links updated with real URLs (no placeholders left)
- [ ] Report Project Links updated with real URLs
- [ ] LinkedIn draft placeholder [INSTRUCTOR TAG] replaced before posting (GitHub + Vercel links already filled)
- [ ] All links opened successfully in a private/incognito window (logged-out check)
- [ ] All five links submitted together in LMS: date/time ______________________

## Suggested publishing order

1. ~~Push this folder's contents to the public repo~~ — done 2026-12-17.
2. ~~Deploy `demo/` on Vercel~~ — done 2026-12-17: https://rnn-vs-lstm-weather-forecasting.vercel.app
3. Record the presentation from `presentation/slides.pdf` + `narration_script.md`; upload to YouTube (public or unlisted).
4. Update README §8 + report links with the real GitHub/Vercel/YouTube URLs; commit/push again.
5. Post on LinkedIn using `linkedin_post_draft.md` + `results/linkedin_project_image.png`; tag the instructor.
6. Incognito-check every link, then submit all links together in LMS.

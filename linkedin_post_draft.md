# LinkedIn Post Draft

**Attach image:** `results/linkedin_project_image.png` (1200×627)
**Before posting:** the GitHub repo and Vercel demo URLs are already filled in; replace
`[INSTRUCTOR TAG]` with the instructor's tagged LinkedIn profile. Confirm the instructor's
correct profile first. Keep the post visibility Public.

---

🌦️ RNN vs LSTM — can a neural network forecast Lahore's temperature?

For my Deep Learning course project at Superior University Lahore, I built two sequence
models completely from scratch in NumPy — no TensorFlow, no PyTorch. Even the
backpropagation through time and the Adam optimiser are hand-written (and verified with
numerical gradient checks ✅).

📊 The task: predict tomorrow's maximum temperature in Lahore from the previous 14 days.
I collected the dataset myself with a script querying the Open-Meteo weather archive —
2,526 days of Lahore weather (2020-01-01 to
2026-11-30) — and used strict chronological train/validation/test
splits so no future information could leak into training.

🏆 Results on the held-out test year (377 days):
• LSTM: MAE 1.34 °C
• RNN: MAE 1.43 °C
• Persistence baseline ("tomorrow = today"): MAE 1.40 °C

The LSTM won — its gated cell state remembers the temperature trend better than the vanilla
RNN. Honest finding: on sudden large-change days both models struggle equally, and the RNN
even finished slightly behind the simple persistence baseline on the test year. Beating
"tomorrow = today" is harder than it looks!

🔗 Project (code, dataset, trained weights): https://github.com/AsadJameel56/rnn-vs-lstm-weather-forecasting
▶️ Live demo (both models run in your browser): https://rnn-vs-lstm-weather-forecasting.vercel.app

Thank you to my instructor [INSTRUCTOR TAG] for the guidance.

#DeepLearning #MachineLearning #LSTM #RNN #TimeSeries #Python #NumPy #WeatherForecasting #SuperiorUniversity

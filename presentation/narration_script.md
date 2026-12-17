# Narration Script — RNN vs LSTM Presentation (~5 minutes)

**How to record:** Open `slides.pdf`, share/record your screen, and read each section
aloud while that slide is on screen. Speak slowly and clearly; about 130 words per minute
gives a total of roughly 5 minutes. Pauses at line breaks are fine — natural is better
than perfect. Total script: about 700 words.

---

## Slide 1 — Title (0:00–0:30)

"Assalam-o-Alaikum. My name is Asad Jameel, roll number SU92-BSCSM-F23-722, from Section
7B. My Deep Learning project compares two sequence models — a basic RNN and an LSTM — on a
weather forecasting problem: predicting tomorrow's maximum temperature in Lahore from the
previous fourteen days."

## Slide 2 — The Problem (0:30–1:00)

"Weather is a sequence problem, because tomorrow depends on the pattern of recent days, not
only on today. So my task is: given fourteen days of Lahore weather, predict the maximum
temperature on day fifteen. I compare the models using MAE — mean absolute error — in
degrees Celsius, on a held-out test year. I also use a simple baseline called persistence,
which says tomorrow will be the same as today. This baseline is surprisingly strong, so
beating it is a real test."

## Slide 3 — Dataset I Collected (1:00–1:40)

"I collected the dataset myself using a Python script. The script queries the Open-Meteo
Historical Weather API for Lahore's coordinates and saves daily maximum and minimum
temperature, precipitation, and wind speed. I collected 2,526
days, from January 2020 to November 2026, with zero missing values. Each input day has six
features, including sine and cosine of the day of year, so the model knows the season. The
target is the change in temperature from today to tomorrow."

## Slide 4 — Chronological Split (1:40–2:10)

"For time series, we must never shuffle the data randomly, because that would leak future
information into training. So I split the data chronologically: about seventy percent for
training, fifteen percent for validation, and fifteen percent — the most recent year — for
testing. Both models use exactly the same splits, and the scaling statistics come from the
training period only."

## Slide 5 — Two Models From Scratch (2:10–2:50)

"Both models are implemented from scratch in NumPy. No TensorFlow, no PyTorch. I wrote the
forward pass, backpropagation through time, the Adam optimiser, and gradient clipping by
hand, and I verified my gradients with a numerical gradient check. The RNN keeps one hidden
state that is overwritten every day. The LSTM adds a cell state with three gates — input,
forget, and output — so it can remember a temperature trend over the full two weeks. Both
models have 32 hidden units and the same training budget, so the
comparison is fair."

## Slide 6 — Training (2:50–3:20)

"Here are the training curves. Validation loss stops improving early — around epoch
11 for the RNN and epoch
12 for the LSTM — so I used early stopping and saved
the best checkpoint. Training longer would only overfit. The validation MAE was about
1.25 degrees for the LSTM and 1.27 for the RNN."

## Slide 7 — Test Results (3:20–4:00)

"On the held-out test year of 377 days, the LSTM achieved
an MAE of 1.34 degrees Celsius. The RNN achieved 1.43 degrees,
and the persistence baseline 1.40 degrees. So the LSTM is the winner, and it
beats the baseline by about 4.6 percent. Honestly, the RNN finished
slightly behind persistence on this test year, even though it beat persistence on
validation. That shows how strong the simple baseline is."

## Slide 8 — Where They Struggle (4:00–4:40)

"Both models struggle most in spring, and on days with a large temperature change. For
example, on 30 May 2026 the temperature dropped from about 39.9 to 28.5 degrees in one
day, and both models missed by more than ten degrees, because nothing in the previous
fourteen days announced that front. The LSTM's advantage is on normal days: it follows the
trend better, with direction accuracy of about
63 percent, compared with
56 percent for the RNN."

## Slide 9 — Conclusion and Demo (4:40–5:10)

"To conclude: the LSTM is the better forecaster for this task, but the gap is modest, and
neither model can predict sudden weather fronts from history alone. The full code, dataset,
trained weights, and report are on GitHub, and the live demo on Vercel runs the actual
trained weights in your browser — you can pick a real test day and compare both models
yourself. Thank you for watching."

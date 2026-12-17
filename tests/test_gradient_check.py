"""Gradient checks for the from-scratch RNN and LSTM.

Run directly:  python tests/test_gradient_check.py
(Also collectable by pytest.) A tiny model (3 inputs, 4 hidden units,
sequence length 5) is checked against central finite differences; the
maximum relative error should be ~1e-7 or smaller.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models import LSTM, VanillaRNN, gradient_check  # noqa: E402

TOLERANCE = 1e-5


def test_rnn_gradient():
    err = gradient_check(VanillaRNN, seed=0)
    print(f"RNN  max relative gradient error: {err:.3e}")
    assert err < TOLERANCE


def test_lstm_gradient():
    err = gradient_check(LSTM, seed=0)
    print(f"LSTM max relative gradient error: {err:.3e}")
    assert err < TOLERANCE


if __name__ == "__main__":
    test_rnn_gradient()
    test_lstm_gradient()
    print("Both gradient checks passed.")

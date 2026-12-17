"""Vanilla RNN and LSTM implemented from scratch in NumPy.

No deep-learning framework is used: forward passes, backpropagation through
time (BPTT), the Adam optimiser and gradient clipping are all hand-written.

Both models read a sequence of daily feature vectors and produce one scalar
(the standardised change in next-day maximum temperature) from the final
hidden state through a linear output layer.

Vanilla RNN (tanh):
    h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h)
    y   = h_T W_hy + b_y

LSTM (gate order in the packed matrices: input, forget, candidate, output):
    i_t = sigmoid(x_t W_xi + h_{t-1} W_hi + b_i)
    f_t = sigmoid(x_t W_xf + h_{t-1} W_hf + b_f)
    g_t = tanh   (x_t W_xg + h_{t-1} W_hg + b_g)
    o_t = sigmoid(x_t W_xo + h_{t-1} W_ho + b_o)
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)
    y   = h_T W_hy + b_y
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class VanillaRNN:
    name = "rnn"

    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator):
        scale_x = np.sqrt(1.0 / input_dim)
        scale_h = np.sqrt(1.0 / hidden_dim)
        self.hidden_dim = hidden_dim
        self.params = {
            "Wxh": rng.normal(0, scale_x, (input_dim, hidden_dim)),
            "Whh": rng.normal(0, scale_h, (hidden_dim, hidden_dim)),
            "bh": np.zeros(hidden_dim),
            "Why": rng.normal(0, scale_h, (hidden_dim, 1)),
            "by": np.zeros(1),
        }

    def forward(self, X: np.ndarray):
        """X: (batch, time, features) -> (pred (batch,1), cache)."""
        p = self.params
        n, t_steps, _ = X.shape
        hs = [np.zeros((n, self.hidden_dim))]
        for t in range(t_steps):
            h = np.tanh(X[:, t] @ p["Wxh"] + hs[-1] @ p["Whh"] + p["bh"])
            hs.append(h)
        pred = hs[-1] @ p["Why"] + p["by"]
        return pred, (X, hs)

    def backward(self, cache, dpred: np.ndarray) -> dict:
        X, hs = cache
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["Why"] = hs[-1].T @ dpred
        grads["by"] = dpred.sum(axis=0)
        dh = dpred @ p["Why"].T
        for t in reversed(range(X.shape[1])):
            dz = dh * (1.0 - hs[t + 1] ** 2)          # through tanh
            grads["Wxh"] += X[:, t].T @ dz
            grads["Whh"] += hs[t].T @ dz
            grads["bh"] += dz.sum(axis=0)
            dh = dz @ p["Whh"].T                       # BPTT to previous step
        return grads

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0].ravel()


class LSTM:
    name = "lstm"

    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator):
        h = hidden_dim
        self.hidden_dim = h
        scale_x = np.sqrt(1.0 / input_dim)
        scale_h = np.sqrt(1.0 / h)
        bias = np.zeros(4 * h)
        bias[h:2 * h] = 1.0  # forget-gate bias = 1: remember by default
        self.params = {
            "Wx": rng.normal(0, scale_x, (input_dim, 4 * h)),
            "Wh": rng.normal(0, scale_h, (h, 4 * h)),
            "b": bias,
            "Why": rng.normal(0, scale_h, (h, 1)),
            "by": np.zeros(1),
        }

    def forward(self, X: np.ndarray):
        p = self.params
        n, t_steps, _ = X.shape
        h_dim = self.hidden_dim
        h = np.zeros((n, h_dim))
        c = np.zeros((n, h_dim))
        cache = []
        for t in range(t_steps):
            z = X[:, t] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = sigmoid(z[:, 0:h_dim])
            f = sigmoid(z[:, h_dim:2 * h_dim])
            g = np.tanh(z[:, 2 * h_dim:3 * h_dim])
            o = sigmoid(z[:, 3 * h_dim:4 * h_dim])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            cache.append((X[:, t], h_prev, c_prev, i, f, g, o, tanh_c))
        pred = h @ p["Why"] + p["by"]
        return pred, (cache, h)

    def backward(self, cache, dpred: np.ndarray) -> dict:
        steps, h_last = cache
        p = self.params
        h_dim = self.hidden_dim
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["Why"] = h_last.T @ dpred
        grads["by"] = dpred.sum(axis=0)
        dh = dpred @ p["Why"].T
        dc = np.zeros_like(dh)
        for t in reversed(range(len(steps))):
            x_t, h_prev, c_prev, i, f, g, o, tanh_c = steps[t]
            do = dh * tanh_c
            dc = dc + dh * o * (1.0 - tanh_c ** 2)
            di = dc * g
            df = dc * c_prev
            dg = dc * i
            dc_prev = dc * f
            dz = np.concatenate([
                di * i * (1.0 - i),        # input gate (sigmoid)
                df * f * (1.0 - f),        # forget gate (sigmoid)
                dg * (1.0 - g ** 2),       # candidate (tanh)
                do * o * (1.0 - o),        # output gate (sigmoid)
            ], axis=1)
            grads["Wx"] += x_t.T @ dz
            grads["Wh"] += h_prev.T @ dz
            grads["b"] += dz.sum(axis=0)
            dh = dz @ p["Wh"].T
            dc = dc_prev
        return grads

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0].ravel()


def mse_loss_and_grad(model, X: np.ndarray, y: np.ndarray):
    """Mean squared error on standardised targets, plus parameter gradients."""
    pred, cache = model.forward(X)
    diff = pred.ravel() - y
    loss = float(np.mean(diff ** 2))
    dpred = (2.0 * diff / len(y)).reshape(-1, 1)
    return loss, model.backward(cache, dpred)


def clip_grads(grads: dict, max_norm: float) -> float:
    """Global-norm gradient clipping (in place). Returns the pre-clip norm."""
    total = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / total
        for g in grads.values():
            g *= scale
    return float(total)


class Adam:
    """Hand-implemented Adam optimiser (Kingma & Ba, 2015)."""

    def __init__(self, params: dict, lr: float = 0.003,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def save_weights(model, path) -> None:
    np.savez(path, **model.params)


def load_weights(model, path) -> None:
    with np.load(path) as data:
        for k in model.params:
            model.params[k] = data[k].astype(np.float64)


def count_parameters(model) -> int:
    return int(sum(v.size for v in model.params.values()))


def gradient_check(model_cls, seed: int = 0, eps: float = 1e-5) -> float:
    """Numerical gradient check on a tiny configuration.

    Returns the maximum relative error between analytic (BPTT) and central
    finite-difference gradients over every parameter.
    """
    rng = np.random.default_rng(seed)
    model = model_cls(input_dim=3, hidden_dim=4, rng=rng)
    X = rng.normal(size=(2, 5, 3))
    y = rng.normal(size=2)
    _, grads = mse_loss_and_grad(model, X, y)
    max_rel = 0.0
    for name, param in model.params.items():
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            original = param[idx]
            param[idx] = original + eps
            loss_plus, _ = mse_loss_and_grad(model, X, y)
            param[idx] = original - eps
            loss_minus, _ = mse_loss_and_grad(model, X, y)
            param[idx] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[name][idx]
            denom = max(1e-8, abs(numeric) + abs(analytic))
            max_rel = max(max_rel, abs(numeric - analytic) / denom)
            it.iternext()
    return float(max_rel)

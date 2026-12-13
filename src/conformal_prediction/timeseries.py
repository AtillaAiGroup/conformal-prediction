"""Time-series conformal: EnbPI-style ensemble residuals + ACI adaptation.

Ideas re-implemented from: Xu & Xie 2021 (EnbPI); Gibbs & Candès 2021
(adaptive conformal inference, ACI). No code copied.
"""
from __future__ import annotations
import math, random
from .conformal import conformal_quantile
from .models import RidgeRegressor

def lag_features(series, t, lags=(1, 2, 3, 7)):
    return [series[t - l] for l in lags] + [sum(series[t-7:t]) / 7.0]

class EnbPIForecaster:
    """Bootstrap-ensemble ridge on lag features; intervals from out-of-bag
    residuals, updated online with a rolling residual window (EnbPI spirit)."""
    def __init__(self, alpha=0.1, n_boot=15, window=60, seed=0):
        self.alpha, self.n_boot, self.window, self.seed = alpha, n_boot, window, seed
    def fit(self, series):
        lags = (1, 2, 3, 7); start = max(lags + (7,))
        X = [lag_features(series, t) for t in range(start, len(series))]
        y = [series[t] for t in range(start, len(series))]
        rng = random.Random(self.seed); n = len(X)
        self.models_ = []; oob_resid = []
        for _ in range(self.n_boot):
            idx = [rng.randrange(n) for _ in range(n)]; inbag = set(idx)
            m = RidgeRegressor(1.0).fit([X[i] for i in idx], [y[i] for i in idx])
            self.models_.append(m)
            oob_resid += [abs(y[i] - m.predict_one(X[i])) for i in range(n) if i not in inbag]
        self.residuals_ = oob_resid[-self.window:]
        self.history_ = list(series); return self
    def _point(self, hist):
        x = lag_features(hist, len(hist))
        return sum(m.predict_one(x) for m in self.models_) / len(self.models_)
    def predict_next(self):
        mu = self._point(self.history_)
        q = conformal_quantile(self.residuals_, self.alpha)
        return mu, mu - q, mu + q
    def update(self, actual):
        mu, lo, hi = self.predict_next()
        self.residuals_.append(abs(actual - mu))
        self.residuals_ = self.residuals_[-self.window:]
        self.history_.append(actual)
        return mu, lo, hi

class ACIWrapper:
    """Adaptive conformal inference: alpha_{t+1} = alpha_t + gamma*(alpha - err_t).
    Wraps any online forecaster exposing residuals_ and _point/history, or use
    standalone with a residual stream via step(residual)."""
    def __init__(self, alpha=0.1, gamma=0.02):
        self.alpha_target, self.alpha, self.gamma = alpha, alpha, gamma
        self.errors_ = []
    def quantile(self, residuals):
        a = min(0.99, max(0.001, self.alpha))
        return conformal_quantile(residuals, a)
    def step(self, covered: bool):
        err = 0 if covered else 1; self.errors_.append(err)
        self.alpha += self.gamma * (self.alpha_target - err)
        self.alpha = min(0.99, max(0.001, self.alpha))
        return self.alpha

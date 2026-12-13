"""Conformal prediction from scratch.

Methods: split conformal (absolute + locally-normalised scores), CV+,
jackknife+, Mondrian (group-conditional), APS/RAPS classification sets,
weighted conformal under covariate shift.

References (ideas re-implemented, no code copied): Vovk et al.; Lei et al.
2018 (distribution-free predictive inference); Barber et al. 2021 (CV+ /
jackknife+); Romano et al. 2020 (APS); Angelopoulos et al. 2021 (RAPS);
Tibshirani et al. 2019 (weighted conformal under covariate shift).
"""
from __future__ import annotations
import math, random
from .models import RidgeRegressor

def conformal_quantile(scores, alpha):
    """Finite-sample corrected quantile: ceil((n+1)(1-alpha))-th order stat."""
    if not 0 < alpha < 1: raise ValueError("alpha in (0,1)")
    s = sorted(scores); n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n: return math.inf
    return s[max(0, k - 1)]

def weighted_quantile(values, weights, alpha):
    """Weighted conformal quantile incl. the test-point mass at +inf.

    weights are calibration likelihood-ratio weights; the test weight is
    appended internally by the caller via `test_weight` handling in
    WeightedSplitConformal. Here: smallest v with cumulative normalised
    weight >= 1-alpha, else +inf.
    """
    pairs = sorted(zip(values, weights)); total = sum(weights)
    if total <= 0: raise ValueError("weights must sum > 0")
    cum = 0.0
    for v, w in pairs:
        cum += w / total
        if cum >= 1 - alpha: return v
    return math.inf

class SplitConformalRegressor:
    def __init__(self, alpha=0.1, normalised=False, lam=1.0):
        self.alpha, self.normalised, self.lam = alpha, normalised, lam
    def _scale(self, x):  # local difficulty proxy: 1 + |x0|
        return 1.0 + abs(x[0]) if self.normalised else 1.0
    def fit(self, X_tr, y_tr, X_cal, y_cal):
        self.model_ = RidgeRegressor(self.lam).fit(X_tr, y_tr)
        scores = [abs(y - self.model_.predict_one(x)) / self._scale(x)
                  for x, y in zip(X_cal, y_cal)]
        self.q_ = conformal_quantile(scores, self.alpha); return self
    def predict_interval(self, X):
        out = []
        for x in X:
            mu = self.model_.predict_one(x); h = self.q_ * self._scale(x)
            out.append((mu - h, mu + h))
        return out

class MondrianConformalRegressor:
    """Group-conditional split conformal: separate quantile per group."""
    def __init__(self, alpha=0.1, lam=1.0): self.alpha, self.lam = alpha, lam
    def fit(self, X_tr, y_tr, X_cal, y_cal, g_cal):
        self.model_ = RidgeRegressor(self.lam).fit(X_tr, y_tr)
        by = {}
        for x, y, g in zip(X_cal, y_cal, g_cal):
            by.setdefault(g, []).append(abs(y - self.model_.predict_one(x)))
        self.q_ = {g: conformal_quantile(s, self.alpha) for g, s in by.items()}
        self.q_global_ = conformal_quantile([s for v in by.values() for s in v], self.alpha)
        return self
    def predict_interval(self, X, groups):
        out = []
        for x, g in zip(X, groups):
            mu = self.model_.predict_one(x); h = self.q_.get(g, self.q_global_)
            out.append((mu - h, mu + h))
        return out

class CVPlusRegressor:
    """K-fold CV+ (Barber et al. 2021): intervals from fold models + LOO residuals."""
    def __init__(self, alpha=0.1, folds=5, lam=1.0, seed=0):
        self.alpha, self.folds, self.lam, self.seed = alpha, folds, lam, seed
    def fit(self, X, y):
        n = len(X); idx = list(range(n)); random.Random(self.seed).shuffle(idx)
        fold_of = {idx[i]: i % self.folds for i in range(n)}
        self.models_ = []
        self.resid_ = [0.0] * n; self.fold_of_ = [fold_of[i] for i in range(n)]
        for f in range(self.folds):
            tr = [i for i in range(n) if fold_of[i] != f]
            m = RidgeRegressor(self.lam).fit([X[i] for i in tr], [y[i] for i in tr])
            self.models_.append(m)
            for i in range(n):
                if fold_of[i] == f: self.resid_[i] = abs(y[i] - m.predict_one(X[i]))
        return self
    def predict_interval(self, X):
        n = len(self.resid_); out = []
        for x in X:
            lows, highs = [], []
            for i in range(n):
                mu = self.models_[self.fold_of_[i]].predict_one(x)
                lows.append(mu - self.resid_[i]); highs.append(mu + self.resid_[i])
            out.append((self._quantile(lows, self.alpha), self._quantile(highs, 1 - self.alpha)))
        return out
    @staticmethod
    def _quantile(vals, level):
        s = sorted(vals); n = len(s)
        k = math.ceil((n + 1) * level)
        return s[min(n - 1, max(0, k - 1))]

class JackknifePlusRegressor(CVPlusRegressor):
    """Jackknife+ = CV+ with leave-one-out folds (use small n)."""
    def __init__(self, alpha=0.1, lam=1.0):
        super().__init__(alpha=alpha, folds=10**9, lam=lam)
    def fit(self, X, y):
        self.folds = len(X); return super().fit(X, y)

class WeightedSplitConformal:
    """Covariate-shift weighted conformal (Tibshirani et al. 2019).

    weight_fn(x) must return the likelihood ratio w(x)=dQ_X/dP_X (known or
    estimated). The test point contributes mass w(x_test) at +infinity.
    """
    def __init__(self, alpha=0.1, weight_fn=None, lam=1.0):
        self.alpha, self.weight_fn, self.lam = alpha, weight_fn, lam
    def fit(self, X_tr, y_tr, X_cal, y_cal):
        self.model_ = RidgeRegressor(self.lam).fit(X_tr, y_tr)
        self.scores_ = [abs(y - self.model_.predict_one(x)) for x, y in zip(X_cal, y_cal)]
        self.weights_ = [self.weight_fn(x) for x in X_cal]; return self
    def predict_interval(self, X):
        out = []
        for x in X:
            w_test = self.weight_fn(x)
            # weighted quantile over calibration scores + inf with w_test
            q = weighted_quantile(self.scores_ + [math.inf],
                                  self.weights_ + [w_test], self.alpha)
            mu = self.model_.predict_one(x); out.append((mu - q, mu + q))
        return out

# --- Classification: APS / RAPS -------------------------------------------------
def aps_score(probs, true_idx, rng=None):
    """Cumulative sorted probability up to and including the true class.
    Randomised version subtracts U * p_true when rng is given."""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    cum = 0.0
    for i in order:
        cum += probs[i]
        if i == true_idx:
            if rng is not None: cum -= rng.random() * probs[i]
            return cum
    return cum

def raps_score(probs, true_idx, lam=0.01, k_reg=1, rng=None):
    """APS score + regularisation lam * max(0, rank - k_reg)."""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    rank = order.index(true_idx) + 1
    return aps_score(probs, true_idx, rng) + lam * max(0, rank - k_reg)

class ConformalClassifier:
    """APS or RAPS prediction sets on top of any predict_proba model."""
    def __init__(self, alpha=0.1, method="aps", lam=0.01, k_reg=1, seed=0):
        self.alpha, self.method, self.lam, self.k_reg, self.seed = alpha, method, lam, k_reg, seed
    def _score(self, probs, idx, rng):
        return (aps_score(probs, idx, rng) if self.method == "aps"
                else raps_score(probs, idx, self.lam, self.k_reg, rng))
    def calibrate(self, model, X_cal, y_cal):
        self.model_ = model; rng = random.Random(self.seed)
        scores = [self._score(model.predict_proba_one(x), model.classes_.index(y), rng)
                  for x, y in zip(X_cal, y_cal)]
        self.qhat_ = conformal_quantile(scores, self.alpha); return self
    def predict_set(self, X):
        rng = random.Random(self.seed + 1); out = []
        for x in X:
            probs = self.model_.predict_proba_one(x)
            order = sorted(range(len(probs)), key=lambda i: -probs[i])
            chosen, cum = [], 0.0
            for rank, i in enumerate(order, start=1):
                penalty = self.lam * max(0, rank - self.k_reg) if self.method == "raps" else 0.0
                # include class while cumulative score (randomised) <= qhat
                if cum + probs[i] * (1 - rng.random()) + penalty <= self.qhat_ or not chosen:
                    chosen.append(self.model_.classes_[i]); cum += probs[i]
                else:
                    break
            out.append(chosen)
        return out

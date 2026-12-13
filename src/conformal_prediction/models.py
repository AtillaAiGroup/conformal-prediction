"""Base models from scratch: ridge regression and softmax logistic regression."""
from __future__ import annotations
import math, random

def _solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12: raise ValueError("singular matrix")
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]; M[r] = [a - f * bb for a, bb in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]

class RidgeRegressor:
    """Ridge with internal standardisation and an unpenalised intercept."""
    def __init__(self, lam: float = 1.0):
        self.lam = lam
    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.mu_ = [sum(r[j] for r in X) / n for j in range(d)]
        self.sd_ = [max(1e-9, math.sqrt(sum((r[j]-self.mu_[j])**2 for r in X)/n)) for j in range(d)]
        self.ybar_ = sum(y) / n
        Z = [[(r[j]-self.mu_[j])/self.sd_[j] for j in range(d)] for r in X]
        A = [[sum(Z[k][i]*Z[k][j] for k in range(n)) + (self.lam if i == j else 0.0)
              for j in range(d)] for i in range(d)]
        b = [sum(Z[k][i]*(y[k]-self.ybar_) for k in range(n)) for i in range(d)]
        self.w_ = _solve(A, b); return self
    def predict_one(self, x):
        return self.ybar_ + sum(self.w_[j]*(x[j]-self.mu_[j])/self.sd_[j] for j in range(len(x)))
    def predict(self, X): return [self.predict_one(x) for x in X]

class SoftmaxRegression:
    """Multinomial logistic regression, full-batch gradient descent."""
    def __init__(self, lr=0.3, epochs=300, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
    def fit(self, X, y):
        n, d = len(X), len(X[0]); self.classes_ = sorted(set(y)); K = len(self.classes_)
        idx = {c: i for i, c in enumerate(self.classes_)}
        self.mu_ = [sum(r[j] for r in X)/n for j in range(d)]
        self.sd_ = [max(1e-9, math.sqrt(sum((r[j]-self.mu_[j])**2 for r in X)/n)) for j in range(d)]
        Z = [[(r[j]-self.mu_[j])/self.sd_[j] for j in range(d)] for r in X]
        W = [[0.0]*d for _ in range(K)]; b = [0.0]*K
        for _ in range(self.epochs):
            gW = [[0.0]*d for _ in range(K)]; gb = [0.0]*K
            for k in range(n):
                logits = [b[c] + sum(W[c][j]*Z[k][j] for j in range(d)) for c in range(K)]
                m = max(logits); ex = [math.exp(v-m) for v in logits]; s = sum(ex)
                p = [e/s for e in ex]
                for c in range(K):
                    diff = p[c] - (1.0 if idx[y[k]] == c else 0.0)
                    gb[c] += diff
                    for j in range(d): gW[c][j] += diff*Z[k][j]
            for c in range(K):
                b[c] -= self.lr*gb[c]/n
                for j in range(d): W[c][j] -= self.lr*(gW[c][j]/n + self.l2*W[c][j])
        self.W_, self.b_ = W, b; return self
    def predict_proba_one(self, x):
        z = [(x[j]-self.mu_[j])/self.sd_[j] for j in range(len(x))]
        logits = [self.b_[c] + sum(self.W_[c][j]*z[j] for j in range(len(z))) for c in range(len(self.classes_))]
        m = max(logits); ex = [math.exp(v-m) for v in logits]; s = sum(ex)
        return [e/s for e in ex]
    def predict_proba(self, X): return [self.predict_proba_one(x) for x in X]

"""Seeded synthetic generators (labelled synthetic; no real-world claims)."""
from __future__ import annotations
import math, random

def make_regression(n=900, seed=42, shift=0.0, heteroscedastic=True):
    """y = sin(2x0)+x1^2/2+0.5x2 + noise*(0.3+|x0|) ; groups by sign(x0).
    shift>0 moves x0 mean (covariate shift); true LR known analytically."""
    rng = random.Random(seed); X, y, g = [], [], []
    for _ in range(n):
        x0 = rng.gauss(shift, 1.0); x1 = rng.gauss(0, 1); x2 = rng.gauss(0, 1)
        sd = (0.3 + abs(x0)) if heteroscedastic else 0.7
        X.append([x0, x1, x2])
        y.append(math.sin(2*x0) + 0.5*x1*x1 + 0.5*x2 + rng.gauss(0, sd))
        g.append("pos" if x0 >= 0 else "neg")
    return X, y, g

def likelihood_ratio(shift):
    """dQ/dP for x0: N(shift,1) vs N(0,1)."""
    return lambda x: math.exp(shift*x[0] - 0.5*shift*shift)

def make_classification(n=900, seed=42, classes=4):
    rng = random.Random(seed)
    centers = [[rng.uniform(-2.5, 2.5) for _ in range(3)] for _ in range(classes)]
    X, y = [], []
    for _ in range(n):
        c = rng.randrange(classes)
        X.append([centers[c][j] + rng.gauss(0, 1.1) for j in range(3)]); y.append(c)
    return X, y

def make_series(n=420, seed=42, shift_at=None):
    rng = random.Random(seed); s = []
    for t in range(n):
        level = 5.0 if (shift_at is not None and t >= shift_at) else 0.0
        s.append(20 + 0.02*t + 3*math.sin(2*math.pi*t/7) + level + rng.gauss(0, 1.0))
    return s

def split(X, y, fracs=(0.5, 0.25, 0.25), seed=0, extra=None):
    idx = list(range(len(X))); random.Random(seed).shuffle(idx)
    a = int(len(X)*fracs[0]); b = a + int(len(X)*fracs[1])
    parts = [idx[:a], idx[a:b], idx[b:]]
    out = [([X[i] for i in p], [y[i] for i in p]) for p in parts]
    if extra is not None:
        out = [(x, yy, [extra[i] for i in p]) for (x, yy), p in zip(out, parts)]
    return out

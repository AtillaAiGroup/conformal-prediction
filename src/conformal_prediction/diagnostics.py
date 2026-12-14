"""Diagnostics and advanced extensions for conformal prediction.

Everything here is computed from realised intervals / scores supplied by
the caller — nothing is simulated or assumed.  Marginal coverage alone can
hide systematic conditional failure, so this module provides:

* the (Winkler) interval score, a proper scoring rule for intervals;
* conformal p-values for split-conformal scores;
* conditional-coverage diagnostics binned by a covariate, by predicted
  width, or by an arbitrary key, each with a Wilson confidence interval;
* a group-conditional audit (worst group, coverage gaps to target);
* an efficiency/coverage trade-off sweep over miscoverage levels ``alpha``
  with its Pareto frontier;
* a coverage-calibration curve (nominal vs empirical across alphas);
* :class:`TimeSeriesSplitConformal`, a strictly chronological
  train/calibrate/test split-conformal forecaster (no shuffling, ever).

References (ideas re-implemented, no code copied): Gneiting & Raftery 2007
(interval score); Vovk et al. (conformal p-values); Gibbs & Candès 2021 and
Xu & Xie 2021 (online / time-series conformal context).  Standard library
only, fully typed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable, Optional, Sequence

from .conformal import conformal_quantile
from .models import RidgeRegressor
from .timeseries import lag_features

Interval = tuple[float, float]

__all__ = [
    "Interval",
    "empirical_coverage",
    "mean_width",
    "wilson_interval",
    "interval_score",
    "mean_interval_score",
    "conformal_pvalues",
    "pvalue_uniformity",
    "ConditionalRow",
    "conditional_coverage",
    "GroupAudit",
    "group_conditional_audit",
    "TradeoffPoint",
    "efficiency_coverage_tradeoff",
    "pareto_frontier",
    "coverage_calibration_curve",
    "TimeSeriesSplitConformal",
]


# --------------------------------------------------------------------------- #
# Basic realised-performance summaries
# --------------------------------------------------------------------------- #
def _check_pairs(intervals: Sequence[Interval], y: Sequence[float]) -> None:
    if len(intervals) != len(y):
        raise ValueError("intervals and y must have the same length")
    if not intervals:
        raise ValueError("at least one interval is required")
    for lo, hi in intervals:
        if lo > hi:
            raise ValueError(f"interval lower bound {lo} exceeds upper {hi}")


def empirical_coverage(intervals: Sequence[Interval], y: Sequence[float]) -> float:
    """Fraction of realised outcomes inside their intervals (measured)."""
    _check_pairs(intervals, y)
    return sum(lo <= v <= hi for (lo, hi), v in zip(intervals, y)) / len(y)


def mean_width(intervals: Sequence[Interval]) -> float:
    """Mean interval width (efficiency; smaller is sharper at equal cover)."""
    if not intervals:
        raise ValueError("at least one interval is required")
    return sum(hi - lo for lo, hi in intervals) / len(intervals)


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%).

    Preferred over the Wald interval for the small per-bin counts typical of
    conditional-coverage diagnostics.
    """
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("require 0 <= successes <= n and n > 0")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------- #
# Interval (Winkler) score
# --------------------------------------------------------------------------- #
def interval_score(interval: Interval, y: float, alpha: float) -> float:
    """Winkler interval score for a central ``1 - alpha`` interval.

    ``S = (hi-lo) + (2/alpha)(lo-y)`` if ``y < lo``, symmetrically above
    ``hi``, else just the width.  It is a proper scoring rule: in
    expectation it is minimised by the true central interval, so it rewards
    sharpness and penalises misses in proportion to their distance.
    Lower is better.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha in (0,1)")
    lo, hi = interval
    if lo > hi:
        raise ValueError("interval lower bound exceeds upper bound")
    if y < lo:
        return (hi - lo) + (2.0 / alpha) * (lo - y)
    if y > hi:
        return (hi - lo) + (2.0 / alpha) * (y - hi)
    return hi - lo


def mean_interval_score(
    intervals: Sequence[Interval], y: Sequence[float], alpha: float
) -> float:
    """Mean Winkler score over realised outcomes (lower is better)."""
    _check_pairs(intervals, y)
    return sum(interval_score(iv, v, alpha) for iv, v in zip(intervals, y)) / len(y)


# --------------------------------------------------------------------------- #
# Conformal p-values
# --------------------------------------------------------------------------- #
def conformal_pvalues(
    calibration_scores: Sequence[float], test_scores: Sequence[float]
) -> list[float]:
    """Split-conformal p-values: ``(1 + #{cal >= test}) / (n_cal + 1)``.

    Under exchangeability each p-value is super-uniform, so a histogram /
    ECDF of p-values on fresh data is a calibration diagnostic: mass piled
    near 0 means the scores are systematically larger than calibration
    (under-coverage), mass near 1 means they are smaller (over-coverage).
    """
    if not calibration_scores:
        raise ValueError("at least one calibration score is required")
    cal = sorted(calibration_scores)
    n = len(cal)
    out: list[float] = []
    for s in test_scores:
        # count of calibration scores >= s via binary search on sorted cal
        lo_i, hi_i = 0, n
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if cal[mid] < s:
                lo_i = mid + 1
            else:
                hi_i = mid
        out.append((1 + (n - lo_i)) / (n + 1))
    return out


def pvalue_uniformity(pvalues: Sequence[float]) -> dict[str, float]:
    """Summarise p-value calibration against the uniform reference.

    Returns the Kolmogorov–Smirnov distance between the empirical CDF and
    the uniform CDF, plus the fraction of p-values at or below 0.10
    (expected ≈ 0.10 under exchangeability).  These are descriptive
    diagnostics on the supplied values, not a formal test with a claimed
    significance level.
    """
    if not pvalues:
        raise ValueError("at least one p-value is required")
    if any(not 0.0 <= p <= 1.0 for p in pvalues):
        raise ValueError("p-values must lie in [0, 1]")
    s = sorted(pvalues)
    n = len(s)
    ks = max(
        max(abs((i + 1) / n - p), abs(i / n - p)) for i, p in enumerate(s)
    )
    return {
        "ks_distance": ks,
        "frac_le_0.10": sum(p <= 0.10 for p in s) / n,
        "mean": sum(s) / n,
    }


# --------------------------------------------------------------------------- #
# Conditional coverage
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConditionalRow:
    """Realised performance inside one bin / group."""

    label: str
    n: int
    coverage: float
    coverage_ci: tuple[float, float]  # Wilson 95% interval
    mean_width: float
    mean_interval_score: float
    gap_to_target: float  # coverage - (1 - alpha); negative = under-covering


def _row(
    label: str,
    intervals: list[Interval],
    y: list[float],
    alpha: float,
) -> ConditionalRow:
    hits = sum(lo <= v <= hi for (lo, hi), v in zip(intervals, y))
    cov = hits / len(y)
    return ConditionalRow(
        label=label,
        n=len(y),
        coverage=cov,
        coverage_ci=wilson_interval(hits, len(y)),
        mean_width=mean_width(intervals),
        mean_interval_score=mean_interval_score(intervals, y, alpha),
        gap_to_target=cov - (1.0 - alpha),
    )


def _fmt_key(v: float) -> str:
    """Compact bin-edge label without scientific notation for small values."""
    if v == 0:
        return "0"
    if abs(v) < 0.01:
        return f"{v:.5f}".rstrip("0")
    return f"{v:.3g}"


def conditional_coverage(
    intervals: Sequence[Interval],
    y: Sequence[float],
    keys: Sequence[float],
    alpha: float = 0.1,
    n_bins: int = 5,
) -> list[ConditionalRow]:
    """Coverage binned by a numeric key (covariate, width, prediction, …).

    Bins are equal-count quantile bins of ``keys`` (ties may make bin sizes
    differ slightly; the realised ``n`` is reported per row).  A method can
    hit 90% marginally while covering, say, 70% in the hardest bin — this is
    the diagnostic that exposes it.  Labels give the realised key range.
    """
    _check_pairs(intervals, y)
    if len(keys) != len(y):
        raise ValueError("keys and y must have the same length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    order = sorted(range(len(y)), key=lambda i: keys[i])
    rows: list[ConditionalRow] = []
    for b in range(n_bins):
        idx = order[b * len(y) // n_bins : (b + 1) * len(y) // n_bins]
        if not idx:
            continue
        label = f"[{_fmt_key(keys[idx[0]])}, {_fmt_key(keys[idx[-1]])}]"
        rows.append(
            _row(label, [intervals[i] for i in idx], [y[i] for i in idx], alpha)
        )
    return rows


@dataclass(frozen=True)
class GroupAudit:
    """Group-conditional audit summary across named groups."""

    rows: tuple[ConditionalRow, ...]
    worst_group: str
    worst_coverage: float
    max_gap: float  # largest |coverage - target| across groups
    coverage_range: float  # max group coverage - min group coverage
    marginal_coverage: float


def group_conditional_audit(
    intervals: Sequence[Interval],
    y: Sequence[float],
    groups: Sequence[Hashable],
    alpha: float = 0.1,
) -> GroupAudit:
    """Audit realised coverage separately for each group.

    Marginal (overall) coverage is reported alongside, never instead of,
    the per-group rows: conformal guarantees are marginal unless the method
    is Mondrian/group-conditional, and this audit quantifies the difference
    on the data actually supplied.
    """
    _check_pairs(intervals, y)
    if len(groups) != len(y):
        raise ValueError("groups and y must have the same length")
    by: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    rows = tuple(
        _row(
            str(g),
            [intervals[i] for i in idx],
            [y[i] for i in idx],
            alpha,
        )
        for g, idx in sorted(by.items(), key=lambda kv: str(kv[0]))
    )
    worst = min(rows, key=lambda r: r.coverage)
    coverages = [r.coverage for r in rows]
    return GroupAudit(
        rows=rows,
        worst_group=worst.label,
        worst_coverage=worst.coverage,
        max_gap=max(abs(r.gap_to_target) for r in rows),
        coverage_range=max(coverages) - min(coverages),
        marginal_coverage=empirical_coverage(intervals, y),
    )


# --------------------------------------------------------------------------- #
# Efficiency / coverage trade-off and calibration across alpha
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TradeoffPoint:
    """One point on the efficiency/coverage trade-off curve."""

    alpha: float
    target_coverage: float
    coverage: float
    mean_width: float
    mean_interval_score: float


def efficiency_coverage_tradeoff(
    calibration_scores: Sequence[float],
    test_predictions: Sequence[float],
    y_test: Sequence[float],
    alphas: Sequence[float] = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01),
    scales: Optional[Sequence[float]] = None,
) -> list[TradeoffPoint]:
    """Sweep ``alpha`` for absolute-residual split conformal, measured on test.

    ``calibration_scores`` are absolute residuals on the calibration split;
    intervals are ``prediction ± q(alpha)`` (times ``scales`` per test point
    if locally normalised scores are used, in which case calibration scores
    must already be divided by their scales).  Every coverage/width/score
    in the result is realised on ``y_test`` — the nominal target is kept in
    a separate field and never substituted for the measurement.
    """
    if len(test_predictions) != len(y_test):
        raise ValueError("test_predictions and y_test must have the same length")
    if scales is not None and len(scales) != len(y_test):
        raise ValueError("scales and y_test must have the same length")
    points: list[TradeoffPoint] = []
    for alpha in alphas:
        q = conformal_quantile(list(calibration_scores), alpha)
        intervals = [
            (mu - q * (scales[i] if scales else 1.0),
             mu + q * (scales[i] if scales else 1.0))
            for i, mu in enumerate(test_predictions)
        ]
        points.append(
            TradeoffPoint(
                alpha=alpha,
                target_coverage=1.0 - alpha,
                coverage=empirical_coverage(intervals, list(y_test)),
                mean_width=mean_width(intervals),
                mean_interval_score=mean_interval_score(
                    intervals, list(y_test), alpha
                ),
            )
        )
    return points


def pareto_frontier(points: Sequence[TradeoffPoint]) -> list[TradeoffPoint]:
    """Non-dominated points: no other point is both narrower and covering more.

    Returned sorted by increasing mean width (hence, on a sane curve,
    increasing coverage).
    """
    frontier = [
        p
        for p in points
        if not any(
            q is not p
            and q.mean_width <= p.mean_width
            and q.coverage >= p.coverage
            and (q.mean_width < p.mean_width or q.coverage > p.coverage)
            for q in points
        )
    ]
    return sorted(frontier, key=lambda p: p.mean_width)


def coverage_calibration_curve(
    calibration_scores: Sequence[float],
    test_predictions: Sequence[float],
    y_test: Sequence[float],
    alphas: Sequence[float] = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02),
) -> list[tuple[float, float]]:
    """(nominal, empirical) coverage pairs across miscoverage levels.

    Perfect calibration lies on the diagonal.  Reuses
    :func:`efficiency_coverage_tradeoff`, so the empirical values are the
    same realised measurements, not a second computation.
    """
    return [
        (p.target_coverage, p.coverage)
        for p in efficiency_coverage_tradeoff(
            calibration_scores, test_predictions, y_test, alphas
        )
    ]


# --------------------------------------------------------------------------- #
# Chronological split conformal for time series
# --------------------------------------------------------------------------- #
class TimeSeriesSplitConformal:
    """Split conformal for a univariate series, respecting time order.

    The history is split chronologically — first ``train_frac`` trains a
    ridge model on lag features, the remaining tail calibrates absolute
    residuals, and no observation is ever used before it occurs (no
    shuffling, unlike iid split conformal).  After each realised value,
    :meth:`update` appends its residual to a rolling calibration window
    (``window=None`` keeps all residuals), so the interval adapts to recent
    volatility while the point model stays fixed.  This is a transparent
    baseline; EnbPI/ACI (see ``timeseries``) are the adaptive alternatives.

    Because serial dependence breaks exchangeability, coverage here is an
    empirical property to be measured online, not a finite-sample guarantee
    — exactly what the rolling-coverage plot is for.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        train_frac: float = 0.6,
        window: Optional[int] = 120,
        lam: float = 1.0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha in (0,1)")
        if not 0 < train_frac < 1:
            raise ValueError("train_frac in (0,1)")
        if window is not None and window < 5:
            raise ValueError("window must be >= 5 or None")
        self.alpha, self.train_frac, self.window, self.lam = (
            alpha,
            train_frac,
            window,
            lam,
        )

    def fit(self, series: Sequence[float]) -> "TimeSeriesSplitConformal":
        """Train on the early segment, calibrate on the later segment."""
        start = 7  # lag_features needs 7 observations of history
        n = len(series)
        cut = int(n * self.train_frac)
        if cut <= start + 5 or n - cut < 5:
            raise ValueError("series too short for a chronological split")
        X = [lag_features(list(series), t) for t in range(start, n)]
        y = [series[t] for t in range(start, n)]
        k = cut - start  # first calibration index within X/y
        self.model_ = RidgeRegressor(self.lam).fit(X[:k], y[:k])
        self.residuals_: list[float] = [
            abs(y[i] - self.model_.predict_one(X[i])) for i in range(k, len(y))
        ]
        if self.window is not None:
            self.residuals_ = self.residuals_[-self.window :]
        self.history_: list[float] = list(series)
        self.n_train_ = k
        self.n_calibration_ = len(y) - k
        return self

    def predict_next(self) -> tuple[float, float, float]:
        """Return ``(point, lo, hi)`` for the next step."""
        x = lag_features(self.history_, len(self.history_))
        mu = self.model_.predict_one(x)
        q = conformal_quantile(self.residuals_, self.alpha)
        return mu, mu - q, mu + q

    def update(self, actual: float) -> tuple[float, float, float]:
        """Record the realised value; returns the interval that was issued."""
        mu, lo, hi = self.predict_next()
        self.residuals_.append(abs(actual - mu))
        if self.window is not None:
            self.residuals_ = self.residuals_[-self.window :]
        self.history_.append(actual)
        return mu, lo, hi


def rolling_coverage(
    covered: Sequence[bool], window: int = 50
) -> list[tuple[int, float]]:
    """Rolling empirical coverage of an online covered/missed stream.

    Returns ``(t, coverage)`` for each full window ending at ``t``
    (1-based count of observations seen).  Used by the plotting module;
    kept here so the number is computed once, in one place.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    out: list[tuple[int, float]] = []
    hits = 0
    for i, ok in enumerate(covered):
        hits += 1 if ok else 0
        if i >= window:
            hits -= 1 if covered[i - window] else 0
        if i + 1 >= window:
            out.append((i + 1, hits / window))
    return out

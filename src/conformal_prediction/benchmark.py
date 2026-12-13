"""Reproducible benchmark: coverage / width / set-size for every method."""
from __future__ import annotations
from .conformal import (SplitConformalRegressor, MondrianConformalRegressor,
    CVPlusRegressor, JackknifePlusRegressor, WeightedSplitConformal, ConformalClassifier)
from .data import make_regression, make_classification, make_series, split, likelihood_ratio
from .models import SoftmaxRegression
from .timeseries import EnbPIForecaster, ACIWrapper

def _cov_width(intervals, y):
    cov = sum(lo <= v <= hi for (lo, hi), v in zip(intervals, y)) / len(y)
    width = sum(hi - lo for lo, hi in intervals) / len(y)
    return round(cov, 3), round(width, 3)

def run_benchmark(alpha=0.1, seed=42):
    rows = {}
    X, y, g = make_regression(900, seed)
    (Xtr, ytr, _), (Xcal, ycal, gcal), (Xte, yte, gte) = split(X, y, seed=1, extra=g)
    rows["split"] = _cov_width(SplitConformalRegressor(alpha).fit(Xtr, ytr, Xcal, ycal).predict_interval(Xte), yte)
    rows["split_normalised"] = _cov_width(SplitConformalRegressor(alpha, normalised=True).fit(Xtr, ytr, Xcal, ycal).predict_interval(Xte), yte)
    mond = MondrianConformalRegressor(alpha).fit(Xtr, ytr, Xcal, ycal, gcal)
    rows["mondrian"] = _cov_width(mond.predict_interval(Xte, gte), yte)
    for grp in ("pos", "neg"):
        idx = [i for i in range(len(yte)) if gte[i] == grp]
        iv = mond.predict_interval([Xte[i] for i in idx], [gte[i] for i in idx])
        rows[f"mondrian_{grp}"] = _cov_width(iv, [yte[i] for i in idx])
    Xcv, ycv = Xtr + Xcal, ytr + ycal
    rows["cv_plus"] = _cov_width(CVPlusRegressor(alpha, folds=5).fit(Xcv, ycv).predict_interval(Xte), yte)
    rows["jackknife_plus"] = _cov_width(JackknifePlusRegressor(alpha).fit(Xcv[:120], ycv[:120]).predict_interval(Xte), yte)
    # covariate shift: train/cal on P, test on Q (x0 mean +1.0)
    Xq, yq, _ = make_regression(400, seed + 7, shift=1.0)
    rows["shift_unweighted"] = _cov_width(SplitConformalRegressor(alpha).fit(Xtr, ytr, Xcal, ycal).predict_interval(Xq), yq)
    rows["shift_weighted"] = _cov_width(WeightedSplitConformal(alpha, likelihood_ratio(1.0)).fit(Xtr, ytr, Xcal, ycal).predict_interval(Xq), yq)
    # classification APS/RAPS
    Xc, yc = make_classification(900, seed)
    (Xtr, ytr), (Xcal, ycal), (Xte, yte) = split(Xc, yc, seed=2)
    clf = SoftmaxRegression().fit(Xtr, ytr)
    for method in ("aps", "raps"):
        cc = ConformalClassifier(alpha, method=method).calibrate(clf, Xcal, ycal)
        sets = cc.predict_set(Xte)
        cov = sum(yte[i] in sets[i] for i in range(len(yte))) / len(yte)
        size = sum(len(s) for s in sets) / len(sets)
        rows[method] = (round(cov, 3), round(size, 3))
    # time series: EnbPI plain vs +ACI under a level shift
    series = make_series(420, seed, shift_at=340)
    for name, use_aci in (("enbpi", False), ("enbpi_aci", True)):
        fc = EnbPIForecaster(alpha).fit(series[:320])
        aci = ACIWrapper(alpha, gamma=0.03); covered = widths = 0; steps = 0
        for t in range(320, 420):
            mu, lo, hi = fc.predict_next()
            if use_aci:
                q = aci.quantile(fc.residuals_); lo, hi = mu - q, mu + q
            ok = lo <= series[t] <= hi
            covered += ok; widths += hi - lo; steps += 1
            if use_aci: aci.step(ok)
            fc.update(series[t])
        rows[name] = (round(covered/steps, 3), round(widths/steps, 3))
    return rows

def format_table(rows):
    lines = ["| Method | Coverage | Mean width / set size |", "|---|---:|---:|"]
    for k, (cov, w) in rows.items():
        lines.append(f"| {k} | {cov:.3f} | {w:.3f} |")
    return "\n".join(lines)

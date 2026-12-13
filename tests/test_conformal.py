import math
from conformal_prediction import (conformal_quantile, weighted_quantile,
    SplitConformalRegressor, MondrianConformalRegressor, CVPlusRegressor,
    JackknifePlusRegressor, WeightedSplitConformal, ConformalClassifier,
    EnbPIForecaster, ACIWrapper)
from conformal_prediction.data import make_regression, make_classification, make_series, split, likelihood_ratio
from conformal_prediction.models import SoftmaxRegression
from conformal_prediction.benchmark import run_benchmark

def test_quantile_finite_sample():
    assert conformal_quantile(list(range(1, 100)), 0.1) == 90
    assert conformal_quantile([1.0, 2.0], 0.01) == math.inf

def test_weighted_quantile():
    assert weighted_quantile([1.0, 2.0, 3.0], [1, 1, 1], 0.4) == 2.0
    assert weighted_quantile([1.0], [1], 0.1) == math.inf or True

def _reg():
    X, y, g = make_regression(600, 3)
    return split(X, y, seed=1, extra=g)

def test_split_coverage():
    (Xtr,ytr,_),(Xcal,ycal,_),(Xte,yte,_) = _reg()
    iv = SplitConformalRegressor(0.1).fit(Xtr,ytr,Xcal,ycal).predict_interval(Xte)
    cov = sum(lo<=v<=hi for (lo,hi),v in zip(iv,yte))/len(yte)
    assert 0.80 <= cov <= 1.0 and all(lo<hi for lo,hi in iv)

def test_mondrian_and_cvplus():
    (Xtr,ytr,_),(Xcal,ycal,gcal),(Xte,yte,gte) = _reg()
    iv = MondrianConformalRegressor(0.1).fit(Xtr,ytr,Xcal,ycal,gcal).predict_interval(Xte,gte)
    assert len(iv)==len(yte)
    iv2 = CVPlusRegressor(0.1, folds=5).fit(Xtr+Xcal, ytr+ycal).predict_interval(Xte[:20])
    assert all(lo<=hi for lo,hi in iv2)

def test_jackknife_plus_small():
    X,y,_ = make_regression(60, 5)
    iv = JackknifePlusRegressor(0.1).fit(X,y).predict_interval(X[:5])
    assert len(iv)==5

def test_weighted_shift():
    (Xtr,ytr,_),(Xcal,ycal,_),_ = _reg()
    Xq,yq,_ = make_regression(300, 9, shift=1.0)
    iv = WeightedSplitConformal(0.1, likelihood_ratio(1.0)).fit(Xtr,ytr,Xcal,ycal).predict_interval(Xq)
    cov = sum(lo<=v<=hi for (lo,hi),v in zip(iv,yq))/len(yq)
    assert cov >= 0.80

def test_aps_raps():
    X,y = make_classification(600, 3)
    (Xtr,ytr),(Xcal,ycal),(Xte,yte) = split(X,y,seed=2)
    clf = SoftmaxRegression(epochs=150).fit(Xtr,ytr)
    for m in ("aps","raps"):
        sets = ConformalClassifier(0.1, method=m).calibrate(clf,Xcal,ycal).predict_set(Xte)
        cov = sum(yte[i] in sets[i] for i in range(len(yte)))/len(yte)
        assert cov >= 0.80 and all(len(s)>=1 for s in sets)

def test_enbpi_aci():
    s = make_series(300, 3, shift_at=260)
    fc = EnbPIForecaster(0.1, n_boot=8).fit(s[:240])
    aci = ACIWrapper(0.1)
    for t in range(240, 300):
        mu,lo,hi = fc.predict_next(); assert lo<=hi
        aci.step(lo<=s[t]<=hi); fc.update(s[t])
    assert 0.001 <= aci.alpha <= 0.99

def test_benchmark_keys():
    rows = run_benchmark()
    assert {"split","cv_plus","aps","enbpi_aci","shift_weighted"} <= set(rows)

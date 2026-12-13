# Conformal Prediction

![Measured results](docs/assets/results.svg)

![Architecture](docs/assets/architecture.svg)


[![CI](https://github.com/AtillaAiGroup/conformal-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/conformal-prediction/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtillaAiGroup/conformal-prediction/blob/main/notebooks/conformal_prediction_colab.ipynb)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

## Abstract

Distribution-free uncertainty quantification, implemented from scratch in
zero-dependency Python (standard library only). The repository covers the
main branches of modern conformal prediction in one auditable codebase:
split conformal regression (absolute and locally normalised scores),
Mondrian group-conditional conformal, CV+ and jackknife+, APS/RAPS
classification prediction sets, EnbPI-style ensemble residuals with ACI
adaptive online calibration for time series, and weighted conformal
inference under covariate shift with a known likelihood ratio. Base models
(ridge regression, softmax logistic regression) are also implemented from
scratch. All reported numbers are empirical coverage measured on seeded
synthetic data — target coverage is never reported as if it were achieved
coverage.

## Method

| Component | Implementation | Reference (idea re-implemented) |
|---|---|---|
| Split conformal | finite-sample corrected quantile ⌈(n+1)(1−α)⌉ | Vovk et al.; Lei et al. 2018 |
| Normalised scores | residual / (1+\|x₀\|) local difficulty | Lei et al. 2018 |
| Mondrian | separate quantile per group | Vovk et al. |
| CV+ / jackknife+ | K-fold / leave-one-out fold models + held-out residuals | Barber et al. 2021 |
| APS / RAPS | cumulative sorted softmax scores, randomised; RAPS rank penalty | Romano et al. 2020; Angelopoulos et al. 2021 |
| EnbPI | bootstrap ensemble, out-of-bag residuals, rolling window | Xu & Xie 2021 |
| ACI | α_{t+1} = α_t + γ(α − err_t) online adaptation | Gibbs & Candès 2021 |
| Weighted conformal | likelihood-ratio weighted quantile, test mass at +∞ | Tibshirani et al. 2019 |

## Experiments

Synthetic data only (generators in `src/conformal_prediction/data.py`),
α = 0.10 (90% target), seed 42. Regression: n=900, heteroscedastic noise;
classification: 4 Gaussian classes; series: weekly seasonality with a level
shift at t=340, evaluated online t=320…419; covariate shift: x₀ mean 0→1
with the analytic likelihood ratio. Reproduce with the command below —
these exact numbers are printed by the benchmark.

| Method | Coverage | Mean width / set size |
|---|---:|---:|
| split | 0.920 | 4.957 |
| split_normalised | 0.916 | 4.854 |
| mondrian | 0.920 | 5.012 |
| mondrian_pos | 0.934 | 5.100 |
| mondrian_neg | 0.908 | 4.933 |
| cv_plus | 0.924 | 5.106 |
| jackknife_plus | 0.867 | 4.418 |
| shift_unweighted | 0.840 | 4.957 |
| shift_weighted | 0.920 | 6.572 |
| aps | 0.902 | 1.409 |
| raps | 0.893 | 1.409 |
| enbpi | 0.900 | 5.646 |
| enbpi_aci | 0.920 | 6.064 |

Findings, stated plainly: (i) split/Mondrian/CV+ meet or exceed the 90%
target on exchangeable data, normalised scores are slightly narrower;
(ii) jackknife+ on n=120 under-covers (0.867) — consistent with its
1−2α worst-case guarantee, not a bug; (iii) under covariate shift,
unweighted coverage collapses to 0.840 and likelihood-ratio weighting
restores 0.920 at the price of wider intervals (6.572 vs 4.957);
(iv) APS/RAPS average 1.41 labels per set at ≈90% coverage;
(v) ACI adaptation improves online coverage under the level shift
(0.900 → 0.920) with wider intervals.

## Reproduce

```bash
git clone https://github.com/AtillaAiGroup/conformal-prediction
cd conformal-prediction
PYTHONPATH=src python -m conformal_prediction benchmark          # table above
PYTHONPATH=src python -m conformal_prediction benchmark --json   # machine-readable
pip install pytest && python -m pytest tests -q                  # 9 tests
```

Or run the self-contained notebook in Colab (badge above) — standard
library only, no installation.

```python
from conformal_prediction import SplitConformalRegressor
iv = SplitConformalRegressor(alpha=0.1).fit(X_tr, y_tr, X_cal, y_cal).predict_interval(X_te)
```

## Limitations

Synthetic benchmarks demonstrate correctness of coverage mechanics, not
real-world performance. Weighted conformal assumes the likelihood ratio is
known (here analytic); estimating it adds error not studied here. EnbPI is
implemented in spirit (bootstrap ensemble + rolling residuals), not as a
line-by-line port. Jackknife+ is O(n) refits — keep n small.

## Citation

```bibtex
@software{atillai_conformal_prediction_2026,
  author = {AtillAI},
  title  = {Conformal Prediction: distribution-free uncertainty quantification from scratch},
  year   = {2026},
  url    = {https://github.com/AtillaAiGroup/conformal-prediction}
}
```

## فارسی

پیاده‌سازی از صفر پیش‌بینی کانفورمال (کمی‌سازی عدم‌قطعیت بدون فرض توزیع) با
پایتون استاندارد و بدون هیچ وابستگی: اسپلیت، Mondrian، ‏CV+ و jackknife+،
مجموعه‌های APS/RAPS، سری زمانی EnbPI/ACI و کانفورمال وزن‌دار تحت شیفت
کوواریت. همه اعداد جدول بالا پوشش تجربی اندازه‌گیری‌شده روی داده مصنوعی
بذردار هستند و با دستور benchmark دقیقاً بازتولید می‌شوند. نوت‌بوک کولب
همراه ریپو بدون نصب اجرا می‌شود.

MIT © AtillAI — https://atillai.ir

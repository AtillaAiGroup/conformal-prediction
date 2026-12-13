# Methods notes
Finite-sample quantile: k=ceil((n+1)(1-alpha)); k>n gives +inf (honest, not clipped).
CV+/jackknife+ intervals use per-observation fold models with held-out residuals;
guarantee is 1-2alpha in the worst case (Barber et al. 2021).
APS/RAPS use randomised cumulative-softmax scores; RAPS adds lam*max(0,rank-k_reg).
Weighted conformal places test mass w(x_test) at +infinity (Tibshirani et al. 2019).
ACI updates alpha online: alpha += gamma*(alpha_target - err) (Gibbs & Candes 2021).
EnbPI here: bootstrap ridge ensemble on lag features, out-of-bag residuals,
rolling residual window updated online (Xu & Xie 2021, in spirit).

# Changelog

## 1.0.0 - 2026-12-17
First public release.
- Discovery pipeline as one refittable object: covariate-adjusted score screening, LASSO with forced
  covariates and bootstrap stability selection over matched sets, final logistic model.
- Whole-pipeline bootstrap optimism, repeated grouped cross-validation, within-set permutation null.
- Matched (within-set) AUC, lag-time-stratified matched AUC, DeLong and likelihood-ratio tests,
  conditional logistic regression for 1:M sets, Benjamini-Hochberg.
- Design simulator with lag-dependent signal; CLI `nccvalid simulate | validate | demo`.
- Experiments E1-E6 (simulations and public Debernardi et al. 2020 urinary biomarker data).

nccvalid v1.0.0 - first public release.

- Discovery pipeline as one refittable object (covariate-adjusted screening, LASSO stability selection over
  matched sets with forced covariates, final logistic models).
- Whole-pipeline bootstrap optimism, repeated grouped cross-validation, within-set permutation null,
  matched (within-set) AUC, lag-stratified matched AUC, DeLong and likelihood-ratio tests, conditional logit.
- Design simulator with lag-dependent signal; CLI `nccvalid simulate | validate | demo`.
- Experiments: 120 simulated null studies (apparent AUC 0.856 vs 0.603 in new data; grouped CV 0.587),
  signal, sample-size and lag scenarios, nested-test check, and public urinary biomarker data
  (Debernardi et al. PLoS Med 2020, CC BY 4.0, fetched by script). Technical note attached.

Motivated by the design of Borgmästars et al., J Gastrointest Oncol 2024 (doi:10.21037/jgo-23-930); independent
code, not affiliated with or endorsed by the authors. Research and education use only; not a medical device.

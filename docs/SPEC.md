# nccvalid: specification (written before the experiments were run, 17 Dec 2026)

## Problem
Pre-diagnostic biomarker studies use nested case-control designs inside cohorts and biobanks:
few future cases (often < 200), each matched to one or more controls, and hundreds of candidate
features (metabolites, proteins). A typical discovery pipeline screens features with univariate
models, selects with LASSO, refits a logistic model and reports the AUC on the same samples.
Each data-driven step makes the same-sample AUC optimistic, and comparing two nested models with
DeLong's test on the same data ignores the selection.

## Source paper
Borgmastars E, Jacobson S, Simm M, et al., Franklin O, Sund M. Metabolomics for early pancreatic
cancer detection in plasma samples from a Swedish prospective population-based biobank.
J Gastrointest Oncol 2024;15(2):755-767. doi:10.21037/jgo-23-930 (open access, PMC11094504).
Design: 82 future cases and 82 matched controls (NSHDS), 408 metabolites, covariate-adjusted
logistic screening (nominal p < 0.05; 12 metabolites), LASSO on 500 bootstrap resamples of
case-control sets (selected in >= 70%: 3 metabolites), final logistic model, AUC 0.784 vs 0.681
without the metabolites (DeLong p = 0.007); no metabolite passed FDR < 0.1.
The NSHDS data are not public and are not used. No code was published; nccvalid is independent.

## What nccvalid adds
1. The whole pipeline as one refittable object (screening, LASSO stability selection with forced
   covariates, final model), so it can be re-run inside resamples.
2. Whole-pipeline bootstrap optimism (Harrell) and repeated grouped CV, resampling matched sets.
3. Matched-pair (within-set) AUC, the discrimination a matched design can support.
4. Within-set permutation null of the whole pipeline.
5. Lag-time-stratified matched AUC with set-bootstrap CIs.
6. Nested-model tests: DeLong vs likelihood-ratio, with and without selection.
7. A design simulator with lag-dependent signal; defaults resemble the source design.

## Experiments (pre-specified)
- E1 Null: 200 simulated studies like the source design, no true feature. Report apparent,
  bootstrap-corrected (20 resamples), grouped 5-fold CV and external (4,000 new sets) AUCs;
  share of studies with DeLong p < 0.05 and LRT p < 0.05 for the selected features.
- E2 Signal: 3 true features (mean shift 0.3 or 0.5 SD, constant or decaying with tau 2 years),
  100 studies each: selection sensitivity, false discovery proportion, estimates vs external truth.
- E3 Sample size: 82, 164, 328 sets; null and 3 x 0.3 SD; 50 studies each (apparent + external).
- E4 Lag: matched AUC by lag interval (<=0.5, 0.5-2, 2-4, 4-6 years) for a marker whose signal
  decays; large simulated cohort and one study of the source size.
- E5 Public data: Debernardi et al. PLoS Med 2020 urinary biomarkers (CC BY 4.0). Controls vs PDAC,
  1:1 matched on sex and age (+-5 years). Covariates age, sex, log creatinine; candidates log LYVE1,
  REG1B, TFF1 plus 97 synthetic noise features (clearly labelled). Apparent vs bootstrap vs CV vs
  permutation null. Context: a PancRISK-like logistic model trained on S1 'Cohort1' and tested on
  'Cohort2' (our split; the paper's training/validation split may differ).
- E6 Nested tests without selection: 2,000 reps, n = 164, 1 or 3 noise features added.

Defaults chosen by us (not stated in the paper; resample counts changed, see Deviations): LASSO lambda by grouped 5-fold CV deviance
(lambda.min), 50 stability resamples in simulations (paper: 500), score test for screening
(asymptotically equal to the Wald test), no imputation (simulated data are complete).

## Acceptance
Tests pass on Python 3.10-3.12, ruff clean, every number in README and tech note read from
results/*.json, research and education use only.

## Deviations recorded during the run (17 Dec 2026)
- Compute: the first E1 run (200 studies, 20 bootstrap and 50 stability resamples) was too slow
  on 2 CPU cores and was stopped. E1 was re-run with 120 studies, 10 whole-pipeline bootstrap
  resamples per study and 30 stability resamples in all simulations (paper: 500).
- Engineering review found that, inside the bootstrap, copies of one matched set could fall into
  different lambda-CV folds. Fixed (`cv_groups` = original set ids) before any reported run;
  rows from the stopped run were discarded.
- Added E1b: the null design with the final model capped at 3 features (the number the source
  paper carried forward), apparent / CV / external only.
- In E1 the bootstrap-corrected value is the study's own apparent value minus the bootstrap
  optimism (same fit as the reported apparent value).
- Post hoc (after the methods review): study-level agreement statistics, 400 replicate studies for
  E4 (spread and CI coverage) and E1c (lambda.1se), all in results/extras.json.

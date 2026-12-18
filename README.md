# nccvalid

[![tests](https://github.com/Decadentry/nccvalid/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/nccvalid/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25395148.svg)](https://doi.org/10.5281/zenodo.25395148)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue)

**Honest internal validation of biomarker discovery in matched nested case-control studies.**
nccvalid turns a typical pre-diagnostic biomarker discovery pipeline (covariate-adjusted screening,
LASSO stability selection, final logistic model, AUC) into one refittable object, so the *whole*
pipeline can be re-run inside resamples of matched sets. It was motivated by the design of
Borgmästars et al., *Metabolomics for early pancreatic cancer detection in plasma samples from a
Swedish prospective population-based biobank*, *J Gastrointest Oncol* 2024;15(2):755-767,
[doi:10.21037/jgo-23-930](https://doi.org/10.21037/jgo-23-930).

> **Research and education use only.** Not a medical device and not for screening, diagnosis or
> treatment decisions. nccvalid is independent work; it is not affiliated with or endorsed by the
> authors of the source paper and does not use their (non-public) NSHDS data. Nothing here is a
> re-analysis or a verdict on their results.

## Why
Pre-diagnostic studies have few future cases (often under 200), each matched to controls, and
hundreds of candidate molecules. Borgmästars et al. studied 82 future pancreatic cancer cases and 82
matched controls with 408 metabolites: logistic screening (12 metabolites at p < 0.05, none after FDR),
LASSO on 500 bootstrap resamples (3 metabolites selected in >= 70%), and a final model whose AUC was
0.784 versus 0.681 without the metabolites (DeLong p = 0.007). The authors called for external
validation. This package asks a narrower, design-level question: **what do such same-sample numbers
look like when the candidates carry no signal, and which internal checks recover the truth?**

## What it does
- `fit_pipeline`: score-test screening adjusted for covariates, L1 logistic regression with forced
  (unpenalised) covariates, bootstrap stability selection over matched sets, final logistic models
  with and without the selected features (plus optional fixed markers such as CA 19-9).
- `bootstrap_optimism`: Harrell's optimism correction with the whole pipeline refitted per resample
  (matched sets resampled as units; lambda-CV folds keep copies of a set together).
- `grouped_cv`: repeated K-fold cross-validation over matched sets, pipeline refitted in every split.
- `permutation_null`: whole-pipeline null by permuting candidate features (or labels) within sets.
- `matched_auc`: within-set concordance, the discrimination a matched design can support;
  `auc_by_lag`: matched AUC by time from sample to diagnosis, with set-bootstrap CIs.
- `delong_test`, `lr_test`, `fit_conditional_logit` (1:M sets), `bh_fdr`, `score_screen`.
- `simulate_ncc`: matched designs with block-correlated features, a shared within-set component and
  signals that fade with lag time; defaults resemble the source design.
- CLI: `nccvalid simulate | validate | demo`.

## Quickstart
```bash
pip install "nccvalid @ git+https://github.com/Decadentry/nccvalid@v1.0.0"
nccvalid demo                                  # one simulated null study, apparent vs corrected
nccvalid simulate --out study.csv --true 3 --effect 0.5
nccvalid validate study.csv --covariates age,sex,sample_year,bmi,smoking,fasting \
    --markers marker --feature-prefix feat_ --boot 50 --cv 5
```
```python
from nccvalid import SimConfig, simulate_ncc, grouped_cv, bootstrap_optimism
d = simulate_ncc(SimConfig(n_sets=82, n_features=408), seed=1)   # no real candidate feature
print(grouped_cv(d["C"], d["M"], d["F"], d["y"], d["sets"], n_repeats=2))
```
Rows need a matched-set id and a 0/1 case indicator; every set needs at least one case and one control.
Impute missing values first.

## Results (all numbers from `results/*.json`)
Simulations use 82 matched pairs and 408 features unless stated. "External" is the unconditional AUC
of each fitted model in a new matched sample of 4,000 sets from the same data-generating process (the
truth the internal estimates try to recover; it is not a population or screening AUC). Base model =
age, sex, sample year, BMI, smoking, fasting and a CA 19-9-like marker. Assumptions of the simulation
(ours, not estimates from the paper): BMI +0.2 SD and smoking log OR 0.5 in cases; the marker is
shifted 1.5 SD x exp(-lag/3 y) in cases; case lags uniform 0.13-5.2 y; matching within +-2 y on age
and sample year; candidate features in correlated blocks (rho 0.3) with a shared within-set component
(ICC 0.2). Simulated grouped CV used one repeat and pools out-of-fold scores across fold models.

**E1: no real candidate (120 simulated studies).** Mean 12.6 features passed screening and 10.4 were
selected. Monte Carlo SE of each mean below: 0.002-0.005 (`results/e1_mcse.json`).

| Mean over studies | AUC base + selected | Gain over base model |
|---|---|---|
| Apparent (same data) | 0.856 | +0.145 |
| Whole-pipeline bootstrap, corrected (10 resamples) | 0.744 | +0.067 |
| Grouped 5-fold CV | 0.587 | -0.083 |
| External (truth) | 0.603 | -0.081 |

DeLong p < 0.05 for "base + selected vs base" in 96.7% of these null studies; likelihood-ratio
p < 0.05 in 98.3%. On average, grouped CV matched the external value (gain -0.083 vs -0.081); in
individual studies agreement was poor (correlation of CV and external gain -0.38, RMSE 0.062), as
expected, because CV estimates the average performance of the procedure rather than of the one fitted
model. The bootstrap correction removed about a third of the optimism on average and still showed a
positive gain in 91% of null studies (CV: 3%; external: 0%). `results/extras.json`,
`docs/figures/e1_null_auc.png`. With the assumed within-set component, the unconditional screening
test was conservative: 3.1% of null features passed p < 0.05.

**E1c (post hoc): lambda.1se instead of lambda.min** (60 null studies): 11.2 features selected,
apparent gain +0.148, grouped CV -0.084, external -0.082, DeLong p < 0.05 in 98.3%. The heavy selection
under the null is not specific to the lambda rule in this design.

**E1b (added after the pre-specified experiments): same null design, final model capped at the 3 most
stable features.** The cap is an artificial device to look at a 3-feature final model; it is not how
any real pipeline arrives at 3 features. Apparent AUC 0.787 vs 0.718 for the base model; apparent gain
+0.069 (5-95%: +0.039 to +0.104); grouped CV gain -0.052; external -0.049; DeLong p < 0.05 in 75% of
studies. These are properties of the simulated design only; whether any real finding holds can be
decided only with independent data.

**E2: three real features among 408** (100 studies each).

| Signal (SD shift in cases) | True features selected (of 3) | False share of selected | Apparent gain | CV gain | External gain |
|---|---|---|---|---|---|
| 0.3, constant | 1.22 | 0.90 | +0.170 | -0.064 | -0.063 |
| 0.5, constant | 2.70 | 0.78 | +0.202 | -0.000 | +0.019 |
| 0.5, fading (tau 2 y) | 0.37 | 0.97 | +0.162 | -0.077 | -0.082 |

**E3: sample size** (50 studies each, 82 / 164 / 328 sets). Null: apparent gain +0.143 / +0.088 / +0.053,
external -0.081 / -0.062 / -0.041. Three features at 0.3 SD: true features selected 1.16 / 2.32 / 2.92,
external gain -0.059 / -0.022 / +0.011.

**E4: lag time** (simulated marker, shift x exp(-lag/3 y); 4,000 sets). Matched AUC 0.803 for samples
within 0.5 years of diagnosis, 0.763 (0.5-2 y), 0.655 (2-4 y), 0.578 (4-6 y); pooled 0.678
(`docs/figures/e4_lag.png`). Across 400 replicate studies of 82 sets (post hoc), per-interval estimates
were imprecise: SD 0.168 / 0.090 / 0.084 / 0.118 (on average 6.1 / 24.5 / 32.0 / 19.4 sets per
interval), and set-bootstrap 95% CIs covered the large-sample value in 63.5% / 92.3% / 92.5% / 90.5% of studies.
With about 6 sets per interval the percentile CI is not reliable.

**E5: public data** (Debernardi et al., *PLoS Med* 2020, S1 Data, CC BY 4.0; at-diagnosis urine samples,
not pre-diagnostic). 118 sex- and age-matched (+-5 y) control/PDAC pairs; candidates = log LYVE1, REG1B,
TFF1 plus 97 synthetic noise columns; covariates age, sex, log creatinine.
- The three real biomarkers were selected in 100%, 95% and 79% of whole-pipeline bootstrap refits;
  noise columns in 9% on average (max 73%). The apparent model also kept 7 noise columns.
- AUC: apparent 0.952, bootstrap-corrected 0.909, grouped CV 0.899; permutation p = 0.0099 (the
  smallest possible with 100 permutations).
- Noise columns alone: apparent AUC 0.719 (DeLong p = 3.4e-05 vs base), corrected 0.573, grouped CV 0.540.
- Greedy matching kept 118 of 199 PDAC cases (a selected subset).
- Context: Debernardi et al. reported AUC 0.936 for controls vs stage I-II PDAC in both halves of a
  random 1:1 split. A PancRISK-like logistic model (age, creatinine, 3 markers) trained on the S1
  `Cohort1` rows had AUC 0.972 on `Cohort2` for controls vs stage I-II (28 cases) and 0.964 for all
  stages (37 PDAC, 102 controls). `Cohort1`/`Cohort2` are not their random split (Cohort1 has 162 PDAC
  and 81 controls), so the numbers are not directly comparable.

**E6: DeLong for nested models without selection** (2,000 reps, n = 164). Adding 1 or 3 pure-noise
features: DeLong p < 0.05 in 0.0% and 0.85% (far below 5%), likelihood-ratio test 4.6% and 6.2%. In line
with Demler et al. (2012), DeLong is the wrong test for nested models (very conservative here). With
data-driven selection (E1) both tests reject far too often: tests must account for the selection, for
example by resampling the whole pipeline (as here) or with independent validation data.

## How the comparison with the source paper should be read
- We **reproduce the design**, not the data: sample size, feature count, screening rule, stability
  threshold and model sequence follow the paper's methods section; effect sizes, correlations and lag
  distributions are our assumptions (`docs/SPEC.md`).
- Choices the paper does not state were made by us: lambda by grouped 5-fold CV deviance (lambda.min,
  15 values down to 0.01 x lambda_max), chosen once and held fixed across stability resamples;
  30 stability resamples in simulations (paper: 500); score-test screening; complete data.
- Deviation: the paper forced only the matching factors (age, sex, sample date) into its LASSO models;
  nccvalid forces all covariates passed as `C` and the fixed markers `M` (in the simulations BMI,
  smoking, fasting and the CA 19-9-like marker as well).
- Under the null, our pipeline kept most screened features (10.4 of 12.6), whereas the paper kept 3 of
  12; the apparent AUCs in E1 therefore reflect our pipeline settings and are not a model of the
  paper's numbers.
- The paper's conditional analyses, OPLS-EP models, symptom and glucose subgroups and survival analysis
  are not covered.

## Limitations
- Simulated feature distributions are Gaussian with simple block correlation; real metabolomics data
  have batch effects, missingness and skewness.
- Whole-pipeline bootstrap used 10 resamples per simulated study (compute) and one configuration.
  Its under-correction under heavy selection with many candidates is known (bootstrap samples share
  about 63% of their sets with the original data); the .632+ and similar estimators were not evaluated.
- The within-set permutation null permutes candidate features within sets, which also breaks their
  links with covariates: it tests "features independent of everything", not "no added value beyond
  the covariates".
- E5 uses diagnostic, not pre-diagnostic, samples and synthetic noise columns; it demonstrates the
  machinery, not early-detection performance.

## Reproduce
```bash
pip install -e ".[dev]"
python -m pytest -q
python experiments/run_simulations.py        # E1-E4, E6 (~20 min on 2 cores; resumable)
(cd experiments && python run_e1b.py)        # E1b (post hoc)
(cd experiments && python run_extras.py)     # agreement, E4 replicates, E1c (post hoc)
python scripts/download_debernardi.py        # S1 Data, CC BY 4.0, sha256 checked, not redistributed
python experiments/run_debernardi.py         # E5
python experiments/make_figures.py
```

## How to cite
Cite the software (version DOI [10.5281/zenodo.25395148](https://doi.org/10.5281/zenodo.25395148); all versions [10.5281/zenodo.25395147](https://doi.org/10.5281/zenodo.25395147); see `CITATION.cff`) and the source paper:
Borgmästars E, Jacobson S, Simm M, et al. Metabolomics for early pancreatic cancer detection in plasma
samples from a Swedish prospective population-based biobank. *J Gastrointest Oncol* 2024;15(2):755-767.
doi:10.21037/jgo-23-930. If you use the E5 data, also cite Debernardi S, et al. *PLoS Med*
2020;17(12):e1003489. doi:10.1371/journal.pmed.1003489.
A short technical note is in `docs/technical_note.pdf` and on Zenodo: [10.5281/zenodo.25395188](https://doi.org/10.5281/zenodo.25395188).

## Acknowledgements
Motivated by the study design of Borgmästars et al. (Umeå University); public data from Debernardi,
Crnogorac-Jurcevic and colleagues. Methods background: Harrell et al. (1996), Ambroise and
McLachlan (2002), DeLong et al. (1988), Demler et al. (2012), Pepe et al. (2013).

MIT licence, © 2026 Hossein Boustani Hezarani / Decadentry.

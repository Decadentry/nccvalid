"""E5: the validation machinery on public urinary biomarker data (Debernardi et al. 2020).

Run scripts/download_debernardi.py first. Writes results/e5_debernardi.json.
The candidate set mixes 3 real biomarkers with 97 synthetic noise features, so that the
pipeline's ability to find real signal among many candidates can be checked.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nccvalid import (
    PipelineConfig,
    auc,
    bootstrap_optimism,
    fit_logistic,
    grouped_cv,
    matched_auc,
    permutation_null,
)
from nccvalid.data import load_debernardi, match_pairs

ROOT = Path(__file__).resolve().parents[1]
CFG = PipelineConfig(stability_boot=100)
MARKERS = ["log_lyve1", "log_reg1b", "log_tff1"]


def main() -> None:
    df = load_debernardi(ROOT / "data" / "debernardi_s1.xlsx")
    out: dict = {"n_rows": int(len(df)),
                 "counts": {f"{c}_{d}": int(n) for (c, d), n in
                            df.groupby(["cohort", "diagnosis"]).size().items()}}
    d = df[df["diagnosis"].isin([1, 3])].copy()
    d["case"] = (d["diagnosis"] == 3).astype(int)

    # Context: PancRISK-like model (age, creatinine, 3 markers), Cohort1 -> Cohort2
    cols = ["age", "log_creatinine"] + MARKERS
    tr, te = d[d["cohort"] == "Cohort1"], d[d["cohort"] == "Cohort2"]
    mu, sd = tr[cols].mean(), tr[cols].std()

    def design(x):
        return np.column_stack([np.ones(len(x)), ((x[cols] - mu) / sd).to_numpy()])

    fit = fit_logistic(design(tr), tr["case"].to_numpy())
    out["pancrisk_like"] = {
        "train_cohort": "Cohort1", "test_cohort": "Cohort2",
        "n_train": int(len(tr)), "n_train_cases": int(tr["case"].sum()),
        "n_test": int(len(te)), "n_test_cases": int(te["case"].sum()),
        "auc_train": auc(tr["case"], design(tr) @ fit.coef),
        "auc_test": auc(te["case"], design(te) @ fit.coef),
    }
    early = te[(te["case"] == 0) | te["stage"].astype(str).str.match(r"^(I|II)[AB]?$")]
    if early["case"].sum() >= 5:
        out["pancrisk_like"]["auc_test_stage_I_II_vs_controls"] = auc(
            early["case"], design(early) @ fit.coef)
        out["pancrisk_like"]["n_test_stage_I_II"] = int(early["case"].sum())

    # Matched design + pipeline with real markers hidden among synthetic noise features
    m = match_pairs(d, caliper=5.0, seed=0)
    rng = np.random.default_rng(2020)
    noise = rng.normal(size=(len(m), 97))
    F = np.column_stack([m[MARKERS].to_numpy(), noise])
    names = MARKERS + [f"noise_{j:02d}" for j in range(97)]
    C = m[["age", "male", "log_creatinine"]].to_numpy(float)
    M = np.zeros((len(m), 0))
    y, sets = m["case"].to_numpy(), m["set_id"].to_numpy()
    out["matched"] = {"n_sets": int(np.unique(sets).size), "caliper_years": 5.0,
                      "n_cases_available": int(d["case"].sum())}
    bo = bootstrap_optimism(C, M, F, y, sets, CFG, n_boot=100, seed=1)
    out["bootstrap"] = {k: bo[k] for k in ("apparent", "optimism", "corrected", "n_boot",
                                           "apparent_delong_p")}
    out["bootstrap"]["apparent_selected"] = [names[i] for i in bo["apparent_selected"]]
    freq = np.array(bo["selection_frequency"])
    out["bootstrap"]["selection_frequency_markers"] = dict(zip(MARKERS, freq[:3].tolist(),
                                                               strict=True))
    out["bootstrap"]["selection_frequency_noise_max"] = float(freq[3:].max())
    out["bootstrap"]["selection_frequency_noise_mean"] = float(freq[3:].mean())
    out["grouped_cv"] = grouped_cv(C, M, F, y, sets, CFG, n_folds=5, n_repeats=5, seed=1)
    out["permutation_features"] = permutation_null(C, M, F, y, sets, CFG, n_perm=100, seed=1)

    # Noise only: what the same pipeline reports when no candidate is real
    bo0 = bootstrap_optimism(C, M, noise, y, sets, CFG, n_boot=100, seed=2)
    out["noise_only"] = {k: bo0[k] for k in ("apparent", "corrected", "apparent_delong_p")}
    out["noise_only"]["n_selected"] = len(bo0["apparent_selected"])
    out["noise_only"]["cv"] = grouped_cv(C, M, noise, y, sets, CFG, n_folds=5, n_repeats=5,
                                         seed=2)
    out["matched_auc_single_markers"] = {k: matched_auc(y, m[k].to_numpy() * s, sets)
                                         for k, s in zip(MARKERS, (1, 1, 1), strict=True)}
    out["pipeline"] = CFG.__dict__
    out["source"] = "Debernardi et al. PLoS Med 2020;17(12):e1003489, S1 Data, CC BY 4.0"
    (ROOT / "results" / "e5_debernardi.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("pancrisk_like", "matched")}, indent=1))
    print(json.dumps(out["bootstrap"], indent=1))


if __name__ == "__main__":
    main()

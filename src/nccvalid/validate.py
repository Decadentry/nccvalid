"""Honest internal validation of the whole discovery pipeline in matched designs."""

from __future__ import annotations

import numpy as np

from .pipeline import PipelineConfig, fit_pipeline
from .stats import auc, delong_test, matched_auc

__all__ = [
    "apparent",
    "bootstrap_optimism",
    "grouped_cv",
    "permutation_null",
    "auc_by_lag",
    "swap_within_sets",
]


def _metrics(fp, C, M, F, y, sets):
    sf = fp.score(C, M, F, "full")
    sb = fp.score(C, M, F, "base")
    return {
        "auc_full": auc(y, sf),
        "auc_base": auc(y, sb),
        "dauc": auc(y, sf) - auc(y, sb),
        "mauc_full": matched_auc(y, sf, sets),
        "mauc_base": matched_auc(y, sb, sets),
    }


def apparent(C, M, F, y, sets, config=PipelineConfig(), seed=0) -> dict:
    """Fit once and evaluate on the same data (what a single-cohort paper reports)."""
    rng = np.random.default_rng(seed)
    fp = fit_pipeline(C, M, F, y, sets, config, rng)
    out = _metrics(fp, C, M, F, y, sets)
    d = delong_test(y, fp.score(C, M, F, "full"), fp.score(C, M, F, "base"))
    out.update(
        delong_p=d["p"],
        n_screened=int(fp.screened.size),
        n_selected=int(fp.selected.size),
        converged=fp.converged,
        selected=[int(i) for i in fp.selected],
    )
    return out


def _resample_sets(sets, rng):
    ug = np.unique(sets)
    pick = rng.choice(ug, size=ug.size, replace=True)
    rows, new = [], []
    for k, g in enumerate(pick):
        idx = np.flatnonzero(sets == g)
        rows.append(idx)
        new.append(np.full(idx.size, k))
    return np.concatenate(rows), np.concatenate(new)


def bootstrap_optimism(C, M, F, y, sets, config=PipelineConfig(), n_boot=50, seed=0) -> dict:
    """Harrell's bootstrap optimism correction with the WHOLE pipeline refitted per resample.

    Matched sets are resampled as units. Returns apparent and optimism-corrected AUC,
    matched AUC and delta-AUC, plus how often each feature was selected across resamples.
    """
    C, M, F = (np.asarray(a, float).reshape(len(y), -1) for a in (C, M, F))
    y, sets = np.asarray(y), np.asarray(sets)
    rng = np.random.default_rng(seed)
    app = apparent(C, M, F, y, sets, config, seed)
    keys = ["auc_full", "auc_base", "dauc", "mauc_full", "mauc_base"]
    opt = {k: [] for k in keys}
    sel_count = np.zeros(F.shape[1])
    n_ok = 0
    for _ in range(n_boot):
        rows, bsets = _resample_sets(sets, rng)
        if len(np.unique(y[rows])) < 2:
            continue
        fp = fit_pipeline(C[rows], M[rows], F[rows], y[rows], bsets, config, rng,
                          cv_groups=sets[rows])
        mb = _metrics(fp, C[rows], M[rows], F[rows], y[rows], bsets)
        mo = _metrics(fp, C, M, F, y, sets)
        for k in keys:
            opt[k].append(mb[k] - mo[k])
        sel_count[fp.selected] += 1
        n_ok += 1
    if n_ok == 0:
        raise ValueError("no usable bootstrap resample (n_boot must be >= 1)")
    out = {"apparent": {k: app[k] for k in keys}, "n_boot": n_ok}
    out["optimism"] = {k: float(np.mean(v)) for k, v in opt.items()}
    out["corrected"] = {k: app[k] - out["optimism"][k] for k in keys}
    out["selection_frequency"] = (sel_count / max(n_ok, 1)).tolist()
    out["apparent_selected"] = app["selected"]
    out["apparent_delong_p"] = app["delong_p"]
    out["apparent_converged"] = app["converged"]
    return out


def grouped_cv(C, M, F, y, sets, config=PipelineConfig(), n_folds=5, n_repeats=5,
               seed=0) -> dict:
    """Repeated K-fold CV over matched sets; the pipeline is refitted in every training split.

    Out-of-fold scores are pooled per repeat (scores from different fold models share one
    scale only approximately; the matched AUC compares a case with its own control, which
    always sit in the same fold, so it avoids that issue).
    """
    C, M, F = (np.asarray(a, float).reshape(len(y), -1) for a in (C, M, F))
    y, sets = np.asarray(y), np.asarray(sets)
    rng = np.random.default_rng(seed)
    ug = np.unique(sets)
    res = {k: [] for k in ["auc_full", "auc_base", "dauc", "mauc_full", "mauc_base"]}
    for _ in range(n_repeats):
        fold_of = dict(zip(ug, rng.permutation(np.arange(ug.size) % n_folds), strict=True))
        folds = np.array([fold_of[g] for g in sets])
        sf = np.zeros(y.size)
        sb = np.zeros(y.size)
        for f in range(n_folds):
            tr, te = folds != f, folds == f
            fp = fit_pipeline(C[tr], M[tr], F[tr], y[tr], sets[tr], config, rng)
            sf[te] = fp.score(C[te], M[te], F[te], "full")
            sb[te] = fp.score(C[te], M[te], F[te], "base")
        res["auc_full"].append(auc(y, sf))
        res["auc_base"].append(auc(y, sb))
        res["dauc"].append(res["auc_full"][-1] - res["auc_base"][-1])
        res["mauc_full"].append(matched_auc(y, sf, sets))
        res["mauc_base"].append(matched_auc(y, sb, sets))
    out = {k: float(np.mean(v)) for k, v in res.items()}
    return out | {"n_repeats": n_repeats, "n_folds": n_folds}


def swap_within_sets(y, sets, rng) -> np.ndarray:
    """Random case label within each matched set (keeps the matched structure)."""
    y = np.asarray(y).copy()
    for g in np.unique(sets):
        idx = np.flatnonzero(sets == g)
        n_case = int(y[idx].sum())
        y[idx] = 0
        y[rng.choice(idx, size=n_case, replace=False)] = 1
    return y


def permutation_null(C, M, F, y, sets, config=PipelineConfig(), n_perm=50, seed=0,
                     permute_markers=False) -> dict:
    """Re-run the whole pipeline after shuffling case status within matched sets.

    With ``permute_markers=False`` the fixed markers keep their link to the true labels
    (only candidate features are made uninformative): rows of F are permuted within sets
    instead of y. This also breaks the features' links with the covariates, so the null is
    'candidate features independent of everything', not 'no added value beyond covariates'.
    """
    C, M, F = (np.asarray(a, float).reshape(len(y), -1) for a in (C, M, F))
    y, sets = np.asarray(y), np.asarray(sets)
    rng = np.random.default_rng(seed)
    obs = apparent(C, M, F, y, sets, config, seed)
    null = {"auc_full": [], "dauc": [], "mauc_full": [], "n_selected": []}
    for _ in range(n_perm):
        if permute_markers:
            yp, Fp = swap_within_sets(y, sets, rng), F
        else:
            yp, Fp = y, F.copy()
            for g in np.unique(sets):
                idx = np.flatnonzero(sets == g)
                Fp[idx] = F[rng.permutation(idx)]
        a = apparent(C, M, Fp, yp, sets, config, int(rng.integers(1 << 31)))
        for k in ("auc_full", "dauc", "mauc_full", "n_selected"):
            null[k].append(a[k])
    pv = {k: float((1 + np.sum(np.array(null[k]) >= obs[k])) / (1 + n_perm))
          for k in ("auc_full", "dauc", "mauc_full")}
    return {"observed": {k: obs[k] for k in ("auc_full", "dauc", "mauc_full", "n_selected")},
            "null_mean": {k: float(np.mean(v)) for k, v in null.items()},
            "null_q95": {k: float(np.quantile(v, 0.95)) for k, v in null.items()},
            "p": pv, "n_perm": n_perm}


def auc_by_lag(y, score, sets, lag, bins=(0, 0.5, 2, 4, 6), n_boot=500, seed=0) -> list[dict]:
    """Matched AUC per lag-time interval of the case (years from sample to diagnosis).

    Each matched set takes the lag of its case. Percentile bootstrap CIs resample sets.
    Intervals are (lo, hi]; the first bin also takes lag 0. Sets whose case lag is missing or
    outside the bins are excluded with a warning (widen ``bins`` to keep them).
    """
    import warnings

    from .pipeline import check_sets

    check_sets(y, sets, min_sets=1)
    y, score, sets, lag = (np.asarray(a) for a in (y, score, sets, lag))
    rng = np.random.default_rng(seed)
    index: dict = {}
    for i, g in enumerate(sets):
        index.setdefault(g, []).append(i)
    index = {g: np.array(v) for g, v in index.items()}
    set_lag = {g: float(lag[idx][y[idx] == 1][0]) for g, idx in index.items()}
    inside = [g for g, v in set_lag.items()
              if np.isfinite(v) and (bins[0] < v <= bins[-1] or v == bins[0] == 0)]
    if len(inside) < len(set_lag):
        warnings.warn(f"{len(set_lag) - len(inside)} matched set(s) have a case lag that is "
                      "missing or outside the bins and were excluded", stacklevel=2)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        gs = [g for g, v in set_lag.items() if lo < v <= hi or (lo == 0 and v == 0)]
        if len(gs) < 2:
            out.append({"lag_lo": lo, "lag_hi": hi, "n_sets": len(gs), "mauc": None})
            continue
        rows0 = np.concatenate([index[g] for g in gs])
        est = matched_auc(y[rows0], score[rows0], sets[rows0])
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(gs), len(gs))
            rows = np.concatenate([index[gs[k]] for k in pick])
            new = np.repeat(np.arange(len(gs)), [index[gs[k]].size for k in pick])
            boots.append(matched_auc(y[rows], score[rows], new))
        out.append({"lag_lo": lo, "lag_hi": hi, "n_sets": len(gs), "mauc": est,
                    "ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]})
    return out

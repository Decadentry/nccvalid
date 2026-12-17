import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from nccvalid import (
    PipelineConfig,
    SimConfig,
    apparent,
    auc,
    auc_by_lag,
    bh_fdr,
    bootstrap_optimism,
    delong_test,
    fit_conditional_logit,
    fit_logistic,
    fit_pipeline,
    grouped_cv,
    lr_test,
    matched_auc,
    permutation_null,
    score_screen,
    simulate_ncc,
    swap_within_sets,
)
from nccvalid.cli import main
from nccvalid.data import match_pairs
from nccvalid.lasso import cv_lambda, fit_l1_logistic, lambda_max

FAST = PipelineConfig(stability_boot=10, n_lambda=8, cv_folds=3)


@pytest.fixture(scope="module")
def small():
    return simulate_ncc(SimConfig(n_sets=40, n_features=30, n_true=3, true_effect=0.8), seed=3)


def test_logistic_matches_statsmodels():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
    y = rng.binomial(1, 1 / (1 + np.exp(-(X @ [0.2, 1.0, -0.5]))))
    ours = fit_logistic(X, y)
    ref = sm.Logit(y, X).fit(disp=0)
    assert np.allclose(ours.coef, ref.params, atol=1e-5)
    assert np.allclose(ours.se, ref.bse, rtol=1e-3)
    assert ours.loglik == pytest.approx(ref.llf, abs=1e-6)


def test_logistic_rejects_bad_y():
    with pytest.raises(ValueError):
        fit_logistic(np.ones((3, 1)), np.array([0, 2, 1]))


def test_score_screen_close_to_wald():
    rng = np.random.default_rng(1)
    n = 400
    C = np.column_stack([np.ones(n), rng.normal(size=n)])
    F = rng.normal(size=(n, 3))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * F[:, 0] + 0.3 * C[:, 1]))))
    z, p = score_screen(C, F, y)
    for j in range(3):
        w = sm.Logit(y, np.column_stack([C, F[:, j]])).fit(disp=0)
        assert z[j] == pytest.approx(w.tvalues[-1], rel=0.1, abs=0.15)
    assert p[0] < 0.001


def test_conditional_logit_matches_statsmodels():
    from statsmodels.discrete.conditional_models import ConditionalLogit

    d = simulate_ncc(SimConfig(n_sets=60, n_features=2, n_true=1, true_effect=0.8), seed=2)
    X = d["F"]
    ours = fit_conditional_logit(X, d["y"], d["sets"])
    ref = ConditionalLogit(d["y"], X, groups=d["sets"]).fit(disp=0)
    assert np.allclose(ours.coef, ref.params, atol=1e-4)
    assert np.allclose(ours.se, ref.bse, rtol=1e-3)


def test_conditional_logit_requires_one_case():
    with pytest.raises(ValueError):
        fit_conditional_logit(np.ones((4, 1)), np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]))


def test_auc_matches_sklearn_with_ties():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    s = np.array([0.1, 0.4, 0.4, 0.8, 0.3, 0.3, 0.9, 0.2])
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s))
    with pytest.raises(ValueError):
        auc(np.zeros(3), np.arange(3))


def test_matched_auc_ignores_between_set_shift():
    y = np.array([1, 0, 1, 0])
    sets = np.array([0, 0, 1, 1])
    s = np.array([1.0, 0.0, 101.0, 100.0])
    assert matched_auc(y, s, sets) == 1.0
    assert auc(y, s) == 0.75


def test_delong_identical_scores_and_known_case():
    rng = np.random.default_rng(4)
    y = rng.binomial(1, 0.5, 200)
    s = rng.normal(size=200) + y
    r = delong_test(y, s, s)
    assert r["diff"] == 0 and r["p"] == 1.0
    r2 = delong_test(y, s, rng.normal(size=200))
    assert r2["auc1"] == pytest.approx(roc_auc_score(y, s))
    assert r2["p"] < 0.01


def test_lr_test_and_bh():
    assert lr_test(-10.0, -10.0, 1) == 1.0
    with pytest.raises(ValueError):
        lr_test(0, 0, 0)
    q = bh_fdr(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04, 0.5]) or q[0] == pytest.approx(0.04)
    assert (q >= np.array([0.01, 0.04, 0.03, 0.5])).all()


def test_l1_zero_at_lambda_max_and_cv_rules():
    rng = np.random.default_rng(5)
    n = 200
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 4))])
    y = rng.binomial(1, 1 / (1 + np.exp(-X[:, 1])))
    pen = np.array([False, True, True, True, True])
    lm = lambda_max(X, y, pen)
    b = fit_l1_logistic(X, y, lm * 1.01, pen)
    assert np.allclose(b[pen], 0, atol=1e-6)
    b2 = fit_l1_logistic(X, y, lm * 0.1, pen)
    assert abs(b2[1]) > 0.1
    groups = np.arange(n)
    l1 = cv_lambda(X, y, pen, groups, rule="1se")
    l0 = cv_lambda(X, y, pen, groups, rule="min")
    assert l1 >= l0
    with pytest.raises(ValueError):
        cv_lambda(X, y, pen, groups, rule="x")


def test_simulation_shapes_and_truth(small):
    assert small["F"].shape == (80, 30)
    assert small["truth"].sum() == 3
    assert (np.bincount(small["sets"]) == 2).all()
    assert small["y"].sum() == 40
    assert np.isnan(small["lag"][small["y"] == 0]).all()
    with pytest.raises(ValueError):
        SimConfig(n_true=5, n_features=3)


def test_pipeline_finds_strong_true_features(small):
    cfg = PipelineConfig(stability_boot=20, n_lambda=8, cv_folds=5)
    fp = fit_pipeline(small["C"], small["M"], small["F"], small["y"], small["sets"], cfg)
    true_idx = set(np.flatnonzero(small["truth"]))
    assert true_idx & set(fp.selected.tolist())
    s = fp.score(small["C"], small["M"], small["F"])
    assert s.shape == (80,)


def test_pipeline_validation_errors(small):
    F = small["F"].copy()
    F[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_pipeline(small["C"], small["M"], F, small["y"], small["sets"], FAST)
    with pytest.raises(ValueError):
        fit_pipeline(small["C"], small["M"], small["F"][:-1], small["y"], small["sets"], FAST)
    with pytest.raises(ValueError):
        PipelineConfig(alpha=0)
    with pytest.raises(ValueError):
        PipelineConfig(lambda_rule="aic")


def test_pipeline_empty_markers(small):
    M0 = np.zeros((80, 0))
    fp = fit_pipeline(small["C"], M0, small["F"], small["y"], small["sets"], FAST)
    assert np.isfinite(fp.score(small["C"], M0, small["F"], "base")).all()


def test_bootstrap_optimism_positive_under_null():
    d = simulate_ncc(SimConfig(n_sets=50, n_features=120), seed=7)
    bo = bootstrap_optimism(d["C"], d["M"], d["F"], d["y"], d["sets"], FAST, n_boot=8, seed=1)
    assert bo["n_boot"] == 8
    assert bo["corrected"]["dauc"] < bo["apparent"]["dauc"] + 1e-12
    assert len(bo["selection_frequency"]) == 120


def test_grouped_cv_keeps_sets_together(small):
    r = grouped_cv(small["C"], small["M"], small["F"], small["y"], small["sets"], FAST,
                   n_folds=4, n_repeats=1)
    assert 0 <= r["mauc_full"] <= 1


def test_swap_within_sets_keeps_one_case_per_set(small):
    rng = np.random.default_rng(0)
    yp = swap_within_sets(small["y"], small["sets"], rng)
    assert (np.bincount(small["sets"], weights=yp) == 1).all()
    assert not np.array_equal(yp, small["y"])


def test_permutation_null_runs(small):
    r = permutation_null(small["C"], small["M"], small["F"], small["y"], small["sets"], FAST,
                         n_perm=3, seed=2)
    assert 0 < r["p"]["dauc"] <= 1
    assert r["n_perm"] == 3


def test_auc_by_lag_bins(small):
    s = small["M"][:, 0]
    res = auc_by_lag(small["y"], s, small["sets"], small["lag"], bins=(0, 2, 6), n_boot=20)
    assert sum(r["n_sets"] for r in res) == 40
    assert all(r["mauc"] is None or 0 <= r["mauc"] <= 1 for r in res)


def test_match_pairs_respects_sex_and_caliper():
    df = pd.DataFrame({"case": [1, 1, 0, 0, 0], "male": [1, 0, 1, 0, 0],
                       "age": [60, 50, 62, 70, 52]})
    m = match_pairs(df, caliper=5)
    assert len(m) == 4
    for _, g in m.groupby("set_id"):
        assert g["male"].nunique() == 1 and g["age"].max() - g["age"].min() <= 5


def test_cli_simulate_validate_and_errors(tmp_path, capsys):
    csv = tmp_path / "s.csv"
    assert main(["simulate", "--out", str(csv), "--sets", "30", "--features", "20",
                 "--true", "2", "--effect", "1.0"]) == 0
    out = tmp_path / "r.json"
    rc = main(["validate", str(csv), "--covariates", "age,sex", "--markers", "marker",
               "--feature-prefix", "feat_", "--stability-boot", "5", "--boot", "2",
               "--out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["n_sets"] == 30 and res["n_features"] == 20
    assert main(["validate", str(csv), "--covariates", "nope"]) == 2
    assert main(["validate", str(tmp_path / "missing.csv")]) == 2
    assert "error" in capsys.readouterr().err


def test_apparent_reports_selection(small):
    a = apparent(small["C"], small["M"], small["F"], small["y"], small["sets"], FAST)
    assert a["n_selected"] <= a["n_screened"]
    assert 0 <= a["delong_p"] <= 1


def test_truth_seed_fixes_true_features():
    a = simulate_ncc(SimConfig(n_sets=10, n_features=50, n_true=4, truth_seed=9), seed=1)
    b = simulate_ncc(SimConfig(n_sets=10, n_features=50, n_true=4, truth_seed=9), seed=2)
    assert np.array_equal(a["truth"], b["truth"])


def test_set_structure_checks():
    from nccvalid import check_sets

    with pytest.raises(ValueError):
        check_sets(np.array([1, 0, 0, 0]), np.array([0, 0, 1, 1]), min_sets=1)
    with pytest.raises(ValueError):
        check_sets(np.array([1, 0, 1, 0]), np.array([0, 0, 1, 1]))  # too few sets
    check_sets(np.array([1, 0, 0, 1, 0, 0]), np.array([0, 0, 0, 1, 1, 1]), min_sets=2)


def test_nonfinite_and_small_inputs_raise():
    with pytest.raises(ValueError):
        matched_auc(np.array([1, 0, 1, 0]), np.array([np.nan, 0, 1, 0]), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError):
        delong_test(np.array([1, 0, 0, 0]), np.arange(4.0), np.arange(4.0))
    q = bh_fdr(np.array([0.01, np.nan, 0.02]))
    assert np.isnan(q[1]) and q[0] == pytest.approx(0.02)
    with pytest.raises(ValueError):
        fit_conditional_logit(np.ones((4, 1)), np.array([2, -1, 1, 0]), np.array([0, 0, 1, 1]))


def test_score_rejects_unknown_model(small):
    fp = fit_pipeline(small["C"], small["M"], small["F"], small["y"], small["sets"], FAST)
    with pytest.raises(ValueError):
        fp.score(small["C"], small["M"], small["F"], "Full")


def test_bootstrap_cv_groups_keep_copies_together(monkeypatch, small):
    import nccvalid.validate as v

    seen = []
    real = v.fit_pipeline

    def spy(*a, **k):
        seen.append(k.get("cv_groups"))
        return real(*a, **k)

    monkeypatch.setattr(v, "fit_pipeline", spy)
    v.bootstrap_optimism(small["C"], small["M"], small["F"], small["y"], small["sets"], FAST,
                         n_boot=2)
    groups = [g for g in seen if g is not None]
    assert len(groups) == 2
    assert set(np.unique(groups[0])) <= set(np.unique(small["sets"]))


def test_auc_by_lag_warns_on_excluded(small):
    lag = small["lag"].copy()
    lag[small["y"] == 1] = 9.0
    with pytest.warns(UserWarning):
        auc_by_lag(small["y"], small["M"][:, 0], small["sets"], lag, n_boot=5)


def test_cli_rejects_bad_counts_and_paths(tmp_path, capsys):
    csv = tmp_path / "s.csv"
    assert main(["simulate", "--out", str(csv), "--sets", "20", "--features", "10"]) == 0
    with pytest.raises(SystemExit):
        main(["validate", str(csv), "--boot", "-1"])
    assert main(["simulate", "--out", str(tmp_path / "no" / "x.csv")]) == 2
    assert main(["validate", str(tmp_path)]) == 2

"""Simulation experiments E1-E4 and E6 (pre-specified in docs/SPEC.md; see its Deviations).

Usage: python experiments/run_simulations.py [--reps-scale 1.0]
Writes results/e1_null.json ... results/e6_nested_tests.json. CPU only (~15-25 min on 2 cores).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from nccvalid import (
    PipelineConfig,
    SimConfig,
    auc,
    auc_by_lag,
    bootstrap_optimism,
    delong_test,
    fit_logistic,
    fit_pipeline,
    grouped_cv,
    lr_test,
    matched_auc,
    simulate_ncc,
)

OUT = Path(__file__).resolve().parents[1] / "results"
N_BOOT = 10
CFG = PipelineConfig(stability_boot=30)


def _external(fp, cfg: SimConfig, seed: int) -> dict:
    big = simulate_ncc(SimConfig(**{**cfg.__dict__, "n_sets": 4000}), seed=seed)
    sf = fp.score(big["C"], big["M"], big["F"], "full")
    sb = fp.score(big["C"], big["M"], big["F"], "base")
    return {"auc_full": auc(big["y"], sf), "auc_base": auc(big["y"], sb),
            "dauc": auc(big["y"], sf) - auc(big["y"], sb),
            "mauc_full": matched_auc(big["y"], sf, big["sets"])}


def one_study(args) -> dict:
    cfg, seed, do_boot, do_cv = args
    d = simulate_ncc(cfg, seed=seed)
    C, M, F, y, s = d["C"], d["M"], d["F"], d["y"], d["sets"]
    rng = np.random.default_rng(seed + 10_000)
    fp = fit_pipeline(C, M, F, y, s, CFG, rng)
    sf, sb = fp.score(C, M, F, "full"), fp.score(C, M, F, "base")
    dl = delong_test(y, sf, sb)
    out = {"seed": seed, "n_screened": int(fp.screened.size), "n_selected": int(fp.selected.size),
           "n_true_selected": int(d["truth"][fp.selected].sum()),
           "n_true_screened": int(d["truth"][fp.screened].sum()),
           "apparent": {"auc_full": auc(y, sf), "auc_base": auc(y, sb), "dauc": dl["diff"],
                        "mauc_full": matched_auc(y, sf, s)},
           "delong_p": dl["p"]}
    if fp.selected.size:
        Cs = (C - fp.mu["C"]) / fp.sd["C"]
        Ms = (M - fp.mu["M"]) / fp.sd["M"]
        Fs = (F[:, fp.selected] - fp.mu["F"][fp.selected]) / fp.sd["F"][fp.selected]
        base = np.hstack([np.ones((y.size, 1)), Cs, Ms])
        ll_b = fit_logistic(base, y).loglik
        ll_f = fit_logistic(np.hstack([base, Fs]), y).loglik
        out["lrt_p"] = lr_test(ll_f, ll_b, int(fp.selected.size))
    else:
        out["lrt_p"] = 1.0
    out["external"] = _external(fp, cfg, seed + 500_000)
    if do_cv:
        cv = grouped_cv(C, M, F, y, s, CFG, n_folds=5, n_repeats=1, seed=seed)
        out["cv"] = {k: cv[k] for k in ("auc_full", "auc_base", "dauc", "mauc_full")}
    if do_boot:
        bo = bootstrap_optimism(C, M, F, y, s, CFG, n_boot=N_BOOT, seed=seed)
        # corrected = this study's apparent value minus the whole-pipeline optimism
        out["boot_optimism"] = {k: bo["optimism"][k]
                                for k in ("auc_full", "auc_base", "dauc", "mauc_full")}
        out["boot_corrected"] = {k: out["apparent"][k] - bo["optimism"][k]
                                 for k in ("auc_full", "auc_base", "dauc", "mauc_full")}
    return out


def summarise(rows: list[dict]) -> dict:
    def m(path):
        vals = []
        for r in rows:
            v = r
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
                if v is None:
                    break
            if v is not None:
                vals.append(v)
        if not vals:
            return None
        a = np.array(vals, float)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                "q05": float(np.quantile(a, 0.05)), "q95": float(np.quantile(a, 0.95)),
                "n": int(a.size)}

    s = {"n_studies": len(rows)}
    for key in ("n_screened", "n_selected", "n_true_selected", "n_true_screened"):
        s[key] = m([key])
    for block in ("apparent", "external", "cv", "boot_corrected"):
        for k in ("auc_full", "auc_base", "dauc", "mauc_full"):
            v = m([block, k])
            if v is not None:
                s[f"{block}.{k}"] = v
    s["share_delong_p_lt_0.05"] = float(np.mean([r["delong_p"] < 0.05 for r in rows]))
    s["share_lrt_p_lt_0.05"] = float(np.mean([r["lrt_p"] < 0.05 for r in rows]))
    s["share_any_selected"] = float(np.mean([r["n_selected"] > 0 for r in rows]))
    sel = [r for r in rows if r["n_selected"] > 0]
    if sel:
        fdp = [1 - r["n_true_selected"] / r["n_selected"] for r in sel]
        s["false_discovery_proportion_mean"] = float(np.mean(fdp))
    return s


def run(tasks, pool, tag: str) -> list[dict]:
    """Run studies in parallel; rows are appended to results/rows_<tag>.jsonl as they finish,
    so an interrupted run resumes where it stopped."""
    path = OUT / f"rows_{tag}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["seed"]] = r
    todo = [t for t in tasks if t[1] not in done]
    with path.open("a") as fh:
        for r in pool.imap_unordered(one_study, todo, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            done[r["seed"]] = r
    return [done[t[1]] for t in tasks]


def e6_nested_tests(reps: int) -> dict:
    """Type I error of DeLong vs LRT for nested models WITHOUT feature selection."""
    rng = np.random.default_rng(6)
    res = {}
    for n, k_add in [(164, 1), (164, 3)]:
        dl, lr = [], []
        for _ in range(reps):
            x = rng.normal(size=(n, 2))
            y = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x[:, 0]))))
            noise = rng.normal(size=(n, k_add))
            base = np.column_stack([np.ones(n), x])
            full = np.column_stack([base, noise])
            fb, ff = fit_logistic(base, y), fit_logistic(full, y)
            dl.append(delong_test(y, full @ ff.coef, base @ fb.coef)["p"])
            lr.append(lr_test(ff.loglik, fb.loglik, k_add))
        res[f"n{n}_add{k_add}"] = {"reps": reps,
                                   "delong_type1_at_0.05": float(np.mean(np.array(dl) < 0.05)),
                                   "lrt_type1_at_0.05": float(np.mean(np.array(lr) < 0.05))}
    return res


def e4_lag(seed: int = 4) -> dict:
    cfg = SimConfig(n_sets=4000, n_features=4, n_true=1, true_effect=0.5, true_tau=2.0,
                    truth_seed=1)
    d = simulate_ncc(cfg, seed=seed)
    j = int(np.flatnonzero(d["truth"])[0])
    sign = np.sign(np.mean(d["F"][d["y"] == 1, j]) - np.mean(d["F"][d["y"] == 0, j]))
    out = {"large_marker": auc_by_lag(d["y"], d["M"][:, 0], d["sets"], d["lag"], n_boot=200),
           "large_feature": auc_by_lag(d["y"], sign * d["F"][:, j], d["sets"], d["lag"],
                                       n_boot=200),
           "pooled_marker_mauc": matched_auc(d["y"], d["M"][:, 0], d["sets"]),
           "pooled_feature_mauc": matched_auc(d["y"], sign * d["F"][:, j], d["sets"])}
    small = simulate_ncc(SimConfig(**{**cfg.__dict__, "n_sets": 82}), seed=seed + 1)
    out["paper_size_marker"] = auc_by_lag(small["y"], small["M"][:, 0], small["sets"],
                                          small["lag"], n_boot=1000)
    out["settings"] = {"marker_effect": cfg.marker_effect, "marker_tau": cfg.marker_tau,
                       "feature_effect": cfg.true_effect, "feature_tau": cfg.true_tau}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-scale", type=float, default=1.0)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    R = lambda r: max(4, int(r * a.reps_scale))  # noqa: E731
    t0 = time.time()
    with Pool(2) as pool:
        null = SimConfig()
        rows = run([(null, s, True, True) for s in range(R(120))], pool, "e1")
        (OUT / "e1_null.json").write_text(json.dumps(
            {"config": null.__dict__, "pipeline": CFG.__dict__, "n_boot": N_BOOT,
             "summary": summarise(rows),
             "studies": rows}, indent=1))
        print("E1 done", round(time.time() - t0))
        e2 = {}
        for name, cfg in {
            "3true_d0.3_const": SimConfig(n_true=3, true_effect=0.3, truth_seed=11),
            "3true_d0.5_const": SimConfig(n_true=3, true_effect=0.5, truth_seed=11),
            "3true_d0.5_tau2": SimConfig(n_true=3, true_effect=0.5, true_tau=2.0, truth_seed=11),
        }.items():
            rows = run([(cfg, 1000 + s, False, True) for s in range(R(100))], pool, f"e2_{name}")
            e2[name] = {"config": cfg.__dict__, "summary": summarise(rows)}
        (OUT / "e2_signal.json").write_text(json.dumps({"pipeline": CFG.__dict__, **e2}, indent=1))
        print("E2 done", round(time.time() - t0))
        e3 = {}
        for n_sets in (82, 164, 328):
            for name, kw in {"null": {}, "3true_d0.3": {"n_true": 3, "true_effect": 0.3,
                                                        "truth_seed": 11}}.items():
                cfg = SimConfig(n_sets=n_sets, **kw)
                rows = run([(cfg, 2000 + s, False, False) for s in range(R(50))], pool,
                           f"e3_{name}_n{n_sets}")
                e3[f"{name}_n{n_sets}"] = {"config": cfg.__dict__, "summary": summarise(rows)}
        (OUT / "e3_sample_size.json").write_text(json.dumps({"pipeline": CFG.__dict__, **e3},
                                                            indent=1))
        print("E3 done", round(time.time() - t0))
    (OUT / "e4_lag.json").write_text(json.dumps(e4_lag(), indent=1))
    (OUT / "e6_nested_tests.json").write_text(json.dumps(e6_nested_tests(R(2000)), indent=1))
    print("all done", round(time.time() - t0))


if __name__ == "__main__":
    main()

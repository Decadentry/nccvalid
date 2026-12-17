"""Post hoc analyses requested by the methods review (added after the pre-specified experiments).

(a) Study-level agreement of internal estimates with the external truth in E1 and E1b.
(b) E4 replicated: 400 studies of 82 sets, spread of lag-interval matched AUCs and CI coverage.
(c) E1c: the E1 null design with lambda.1se instead of lambda.min (60 studies).
Writes results/extras.json. Run from the experiments/ directory after run_simulations.py and
run_e1b.py.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
import run_simulations as rs

from nccvalid import PipelineConfig, SimConfig, auc_by_lag, simulate_ncc


def agreement(path) -> dict:
    rows = json.loads((rs.OUT / path).read_text())["studies"]
    out = {"n_studies": len(rows)}
    ext = {k: np.array([r["external"][k] for r in rows]) for k in ("auc_full", "dauc")}
    for block in ("cv", "boot_corrected", "apparent"):
        if block not in rows[0]:
            continue
        for k in ("auc_full", "dauc"):
            v = np.array([r[block][k] for r in rows])
            out[f"{block}.{k}"] = {
                "mean_minus_external": float(np.mean(v - ext[k])),
                "rmse_vs_external": float(np.sqrt(np.mean((v - ext[k]) ** 2))),
                "corr_with_external": float(np.corrcoef(v, ext[k])[0, 1]),
            }
        v = np.array([r[block]["dauc"] for r in rows])
        out[f"{block}.share_dauc_gt_0"] = float(np.mean(v > 0))
    out["external.share_dauc_gt_0"] = float(np.mean(ext["dauc"] > 0))
    out["screened_share_of_408"] = float(np.mean([r["n_screened"] for r in rows]) / 408)
    return out


def _lag_one(seed):
    cfg = SimConfig(n_sets=82, n_features=4, n_true=1, true_effect=0.5, true_tau=2.0,
                    truth_seed=1)
    d = simulate_ncc(cfg, seed=seed)
    return auc_by_lag(d["y"], d["M"][:, 0], d["sets"], d["lag"], n_boot=200, seed=seed)


def e4_replicates(pool, n=400) -> dict:
    truth = json.loads((rs.OUT / "e4_lag.json").read_text())["large_marker"]
    reps = pool.map(_lag_one, range(10_000, 10_000 + n))
    out = {"n_studies": n, "bins": []}
    for b, t in enumerate(truth):
        est = np.array([r[b]["mauc"] for r in reps if r[b]["mauc"] is not None])
        cov = [r[b]["ci"][0] <= t["mauc"] <= r[b]["ci"][1]
               for r in reps if r[b]["mauc"] is not None]
        out["bins"].append({"lag_lo": t["lag_lo"], "lag_hi": t["lag_hi"],
                            "large_sample_mauc": t["mauc"], "mean": float(est.mean()),
                            "sd": float(est.std(ddof=1)),
                            "q025": float(np.quantile(est, 0.025)),
                            "q975": float(np.quantile(est, 0.975)),
                            "ci95_coverage": float(np.mean(cov)),
                            "mean_n_sets": float(np.mean([r[b]["n_sets"] for r in reps]))})
    return out


def main() -> None:
    res = {"e1_agreement": agreement("e1_null.json"),
           "e1b_agreement": agreement("e1b_null_top3.json")}
    with Pool(2) as pool:
        res["e4_replicates"] = e4_replicates(pool)
        rs.CFG = PipelineConfig(stability_boot=30, lambda_rule="1se")
        rows = rs.run([(SimConfig(), 7000 + s, False, True) for s in range(60)], pool, "e1c")
    res["e1c_lambda_1se"] = {"pipeline": rs.CFG.__dict__, "summary": rs.summarise(rows)}
    (rs.OUT / "extras.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()

"""Command line interface: ``nccvalid simulate | validate | demo``."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from .pipeline import PipelineConfig
from .simulate import SimConfig, simulate_ncc
from .validate import apparent, bootstrap_optimism, grouped_cv, permutation_null

DISCLAIMER = "Research and education use only. Not a medical device."


def _cols(s: str | None) -> list[str]:
    return [c.strip() for c in s.split(",") if c.strip()] if s else []


def _sim_frame(d: dict) -> pd.DataFrame:
    df = pd.DataFrame(d["C"], columns=d["covariate_names"])
    df.insert(0, "set_id", d["sets"])
    df.insert(1, "case", d["y"])
    df["lag_years"] = d["lag"]
    df["marker"] = d["M"][:, 0]
    feats = pd.DataFrame(d["F"], columns=[f"feat_{j:03d}" for j in range(d["F"].shape[1])])
    return pd.concat([df, feats], axis=1)


def cmd_simulate(a) -> int:
    cfg = SimConfig(n_sets=a.sets, controls_per_case=a.controls, n_features=a.features,
                    n_true=a.true, true_effect=a.effect)
    df = _sim_frame(simulate_ncc(cfg, seed=a.seed))
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} rows x {df.shape[1]} columns to {a.out}")
    return 0


def cmd_validate(a) -> int:
    df = pd.read_csv(a.csv)
    need = [a.case, a.set] + _cols(a.covariates) + _cols(a.markers)
    miss = [c for c in need if c not in df.columns]
    if miss:
        print(f"error: columns not found: {miss}", file=sys.stderr)
        return 2
    feats = [c for c in df.columns if c.startswith(a.feature_prefix)] if a.feature_prefix else []
    feats = [c for c in feats if c not in need]
    if not feats:
        print("error: no feature columns (use --feature-prefix)", file=sys.stderr)
        return 2
    sub = df[need + feats]
    if sub.isna().any().any():
        print("error: missing values in the selected columns; impute first", file=sys.stderr)
        return 2
    y = sub[a.case].to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        print("error: case column must be 0/1", file=sys.stderr)
        return 2
    C = sub[_cols(a.covariates)].to_numpy(float).reshape(len(sub), -1)
    M = sub[_cols(a.markers)].to_numpy(float).reshape(len(sub), -1)
    F = sub[feats].to_numpy(float)
    sets = sub[a.set].to_numpy()
    cfg = PipelineConfig(alpha=a.alpha, stability_boot=a.stability_boot, stability=a.stability,
                         lambda_rule=a.lambda_rule)
    out = {"n_rows": int(len(sub)), "n_sets": int(np.unique(sets).size), "n_features": len(feats)}
    app = apparent(C, M, F, y, sets, cfg, a.seed)
    app["selected"] = [feats[i] for i in app["selected"]]
    out["apparent"] = app
    if a.boot:
        bo = bootstrap_optimism(C, M, F, y, sets, cfg, n_boot=a.boot, seed=a.seed)
        bo.pop("selection_frequency")
        bo.pop("apparent_selected")
        out["bootstrap"] = bo
    if a.cv:
        out["grouped_cv"] = grouped_cv(C, M, F, y, sets, cfg, n_repeats=a.cv, seed=a.seed)
    if a.perm:
        out["permutation"] = permutation_null(C, M, F, y, sets, cfg, n_perm=a.perm, seed=a.seed)
    out["note"] = DISCLAIMER
    text = json.dumps(out, indent=2, allow_nan=False)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    print(text)
    return 0


def cmd_demo(a) -> int:
    d = simulate_ncc(SimConfig(), seed=a.seed)
    cfg = PipelineConfig(stability_boot=50)
    bo = bootstrap_optimism(d["C"], d["M"], d["F"], d["y"], d["sets"], cfg, n_boot=a.boot,
                            seed=a.seed)
    print("Simulated null study: 82 matched pairs, 408 features, none truly associated.")
    for k in ("auc_base", "auc_full", "dauc", "mauc_full"):
        app, cor = bo["apparent"][k], bo["corrected"][k]
        print(f"  {k:10s} apparent {app:.3f}  optimism-corrected {cor:.3f}")
    print(f"  apparent DeLong p (full vs base) = {bo['apparent_delong_p']:.4f}")
    print(DISCLAIMER)
    return 0


def _nonneg(s: str) -> int:
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _pos(s: str) -> int:
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nccvalid", description=__doc__ + " " + DISCLAIMER)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="write a simulated matched study as CSV")
    s.add_argument("--out", required=True)
    s.add_argument("--sets", type=_pos, default=82)
    s.add_argument("--controls", type=_pos, default=1)
    s.add_argument("--features", type=_pos, default=408)
    s.add_argument("--true", type=_nonneg, default=0)
    s.add_argument("--effect", type=float, default=0.4)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_simulate)
    v = sub.add_parser("validate", help="validate the discovery pipeline on a CSV")
    v.add_argument("csv")
    v.add_argument("--case", default="case")
    v.add_argument("--set", default="set_id")
    v.add_argument("--covariates", default="")
    v.add_argument("--markers", default="")
    v.add_argument("--feature-prefix", default="feat_")
    v.add_argument("--alpha", type=float, default=0.05)
    v.add_argument("--stability-boot", type=_pos, default=100)
    v.add_argument("--stability", type=float, default=0.7)
    v.add_argument("--lambda-rule", choices=["min", "1se"], default="min")
    v.add_argument("--boot", type=_nonneg, default=50,
                   help="bootstrap optimism resamples (0 = skip)")
    v.add_argument("--cv", type=_nonneg, default=0, help="repeats of grouped 5-fold CV (0 = skip)")
    v.add_argument("--perm", type=_nonneg, default=0, help="within-set permutations (0 = skip)")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--out", default="")
    v.set_defaults(func=cmd_validate)
    d = sub.add_parser("demo", help="quick null-simulation demo")
    d.add_argument("--boot", type=_pos, default=20)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

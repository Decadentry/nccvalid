"""Public demonstration data: Debernardi et al. (PLoS Med 2020) urinary biomarker data.

The S1 Data spreadsheet of doi:10.1371/journal.pmed.1003489 is published under CC BY 4.0.
It is fetched by ``scripts/download_debernardi.py`` and never redistributed with this package.
These are diagnostic (at-diagnosis) samples, not pre-diagnostic ones: the demo shows the
validation machinery on real biomarker distributions, not early-detection performance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["S1_URL", "S1_SHA256", "load_debernardi", "match_pairs"]

S1_URL = ("https://journals.plos.org/plosmedicine/article/file?"
          "id=10.1371/journal.pmed.1003489.s009&type=supplementary")
S1_SHA256 = "ff06f003587b57bb3502ce4278050e8ddff970d1ec0c2620ddc6c6a29f8b66af"

_COLS = {
    "Sample ID": "sample_id",
    "Patient's Cohort": "cohort",
    "Sample Origin": "origin",
    "Age": "age",
    "Sex": "sex",
    "Diagnosis (1=Control, 2=Benign, 3=PDAC)": "diagnosis",
    "Stage": "stage",
    "Plasma CA19-9 U/ml": "ca19_9",
    "Creatinine mg/ml": "creatinine",
    "LYVE1 ng/ml": "lyve1",
    "REG1B ng/ml": "reg1b",
    "TFF1 ng/ml": "tff1",
}


def load_debernardi(path: str | Path) -> pd.DataFrame:
    """Read the S1 Data workbook into a tidy frame (diagnosis 1/2/3 kept as given)."""
    df = pd.read_excel(path, sheet_name="SAMPLES")
    missing = [c for c in _COLS if c not in df.columns]
    if missing:
        raise ValueError(f"unexpected workbook layout; missing columns {missing}")
    df = df[list(_COLS)].rename(columns=_COLS)
    df = df.dropna(subset=["diagnosis", "age", "sex"]).copy()
    df["diagnosis"] = df["diagnosis"].astype(int)
    df["male"] = (df["sex"].str.upper() == "M").astype(int)
    for c in ("creatinine", "lyve1", "reg1b", "tff1"):
        df[f"log_{c}"] = np.log(df[c].clip(lower=1e-4))
    return df.reset_index(drop=True)


def match_pairs(df: pd.DataFrame, case_col: str = "case", caliper: float = 5.0,
                seed: int = 0) -> pd.DataFrame:
    """Greedy 1:1 matching of cases to controls on sex and age (within ``caliper`` years).

    Cases are processed in random order; each control is used at most once. Unmatched
    cases are dropped. Returns the matched rows with a ``set_id`` column.
    """
    rng = np.random.default_rng(seed)
    cases = df.index[df[case_col] == 1].to_numpy()
    controls = set(df.index[df[case_col] == 0])
    rows, sets = [], []
    for k, i in enumerate(rng.permutation(cases)):
        cand = [j for j in controls if df.at[j, "male"] == df.at[i, "male"]
                and abs(df.at[j, "age"] - df.at[i, "age"]) <= caliper]
        if not cand:
            continue
        j = min(cand, key=lambda c: (abs(df.at[c, "age"] - df.at[i, "age"]), c))
        controls.remove(j)
        rows += [i, j]
        sets += [k, k]
    out = df.loc[rows].copy()
    out["set_id"] = sets
    return out.reset_index(drop=True)

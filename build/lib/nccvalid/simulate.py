"""Simulate a matched nested case-control biomarker study with lag-dependent signal.

Defaults are set to resemble the design of Borgmastars et al. (J Gastrointest Oncol 2024):
82 matched 1:1 sets, 408 features, case samples taken 0.13-5.2 years before diagnosis.
All effect sizes are assumptions of the simulation, not estimates from that study.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SimConfig", "simulate_ncc"]


@dataclass(frozen=True)
class SimConfig:
    """Design and signal settings of one simulated study."""

    n_sets: int = 82
    controls_per_case: int = 1
    n_features: int = 408
    n_true: int = 0
    true_effect: float = 0.4  # case-control mean shift (SD units) at lag 0
    true_tau: float | None = None  # signal halves every tau*ln2 years; None = constant
    block_size: int = 8
    block_rho: float = 0.3
    set_icc: float = 0.2  # shared within-set component (batch, storage, run order)
    marker_effect: float = 1.5  # fixed marker (CA 19-9-like) shift at lag 0, SD units
    marker_tau: float = 3.0
    lag_min: float = 0.13
    lag_max: float = 5.2
    bmi_effect: float = 0.2
    smoking_log_or: float = 0.5
    truth_seed: int | None = None  # fix which features are true (and their signs) across studies

    def __post_init__(self):
        if self.n_sets < 2 or self.controls_per_case < 1:
            raise ValueError("need >= 2 sets and >= 1 control per case")
        if not 0 <= self.n_true <= self.n_features:
            raise ValueError("n_true must be between 0 and n_features")
        if not 0 <= self.block_rho < 1 or not 0 <= self.set_icc < 1:
            raise ValueError("correlations must be in [0, 1)")


def _decay(lag, tau):
    if tau is None:
        return np.ones_like(lag)
    return np.exp(-lag / tau)


def simulate_ncc(cfg: SimConfig = SimConfig(), seed: int | None = 0) -> dict:
    """Return a dict with C (covariates), M (marker), F (features), y, sets, lag, truth.

    Covariates: age, sex, sample year (shared within a set: matched), BMI, smoking, fasting.
    """
    rng = np.random.default_rng(seed)
    k = 1 + cfg.controls_per_case
    n = cfg.n_sets * k
    sets = np.repeat(np.arange(cfg.n_sets), k)
    y = np.tile(np.r_[1, np.zeros(cfg.controls_per_case)], cfg.n_sets).astype(int)
    lag_case = rng.uniform(cfg.lag_min, cfg.lag_max, cfg.n_sets)
    lag = np.where(y == 1, lag_case[sets], np.nan)
    age = np.repeat(rng.normal(58, 7, cfg.n_sets), k) + rng.uniform(-2, 2, n)
    sex = np.repeat(rng.binomial(1, 0.65, cfg.n_sets), k)
    year = np.repeat(rng.uniform(1986, 2014, cfg.n_sets), k) + rng.uniform(-2, 2, n)
    bmi = rng.normal(26, 4, n) + 4 * cfg.bmi_effect * y
    p_smoke = 1 / (1 + np.exp(-(-1.2 + cfg.smoking_log_or * y)))
    smoking = rng.binomial(1, p_smoke)
    fasting = rng.binomial(1, 0.66, n)
    C = np.column_stack([age, sex, year, bmi, smoking, fasting]).astype(float)

    sig_case = np.where(y == 1, 1.0, 0.0)
    lag0 = np.nan_to_num(lag, nan=0.0)
    m_shift = cfg.marker_effect * sig_case * _decay(lag0, cfg.marker_tau)
    M = (m_shift + rng.normal(0, 1, n))[:, None]

    p = cfg.n_features
    n_blocks = int(np.ceil(p / cfg.block_size))
    block_of = np.arange(p) // cfg.block_size
    Z = rng.normal(size=(n, n_blocks))[:, block_of]
    S = rng.normal(size=(cfg.n_sets, p))[sets]
    E = rng.normal(size=(n, p))
    a = np.sqrt(cfg.block_rho)
    s = np.sqrt(cfg.set_icc)
    F = a * Z + s * S + np.sqrt(max(1 - cfg.block_rho - cfg.set_icc, 1e-6)) * E
    truth = np.zeros(p, bool)
    if cfg.n_true:
        trng = rng if cfg.truth_seed is None else np.random.default_rng(cfg.truth_seed)
        true_idx = trng.choice(p, cfg.n_true, replace=False)
        truth[true_idx] = True
        sign = trng.choice([-1.0, 1.0], cfg.n_true)
        F[:, true_idx] += (sig_case * _decay(lag0, cfg.true_tau))[:, None] * cfg.true_effect * sign
    return {"C": C, "M": M, "F": F, "y": y, "sets": sets, "lag": lag, "truth": truth,
            "covariate_names": ["age", "sex", "sample_year", "bmi", "smoking", "fasting"]}

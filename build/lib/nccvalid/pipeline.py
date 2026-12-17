"""The discovery pipeline of a typical pre-diagnostic biomarker study, as one refittable object.

Steps (each configurable): standardise -> univariate screening adjusted for covariates
(p < alpha) -> LASSO with forced covariates on the screened features, repeated on bootstrap
resamples of matched sets -> keep features selected in >= ``stability`` of resamples ->
final unpenalised logistic model (covariates + fixed markers + selected features).

Because the whole sequence is one ``fit`` call, it can be re-run inside resamples, which is
what honest internal validation needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lasso import cv_lambda, fit_l1_logistic
from .stats import fit_logistic, score_screen

__all__ = ["PipelineConfig", "FittedPipeline", "fit_pipeline"]


@dataclass(frozen=True)
class PipelineConfig:
    """Settings of the discovery pipeline (defaults follow the source paper's description)."""

    alpha: float = 0.05
    stability_boot: int = 100
    stability: float = 0.70
    n_lambda: int = 15
    cv_folds: int = 5
    max_selected: int | None = None
    lambda_rule: str = "min"

    def __post_init__(self):
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 < self.stability <= 1:
            raise ValueError("stability must be in (0, 1]")
        if self.lambda_rule not in ("min", "1se"):
            raise ValueError("lambda_rule must be 'min' or '1se'")
        if self.stability_boot < 1:
            raise ValueError("stability_boot must be >= 1")


@dataclass
class FittedPipeline:
    """A fitted pipeline: what was selected and the two final models."""

    screened: np.ndarray
    selected: np.ndarray
    frequency: np.ndarray
    lam: float
    mu: dict = field(repr=False)
    sd: dict = field(repr=False)
    coef_full: np.ndarray = field(repr=False)
    coef_base: np.ndarray = field(repr=False)

    def _design(self, C, M, F, which):
        n = C.shape[0]
        cols = [np.ones((n, 1)), (C - self.mu["C"]) / self.sd["C"]]
        if M.shape[1]:
            cols.append((M - self.mu["M"]) / self.sd["M"])
        if which == "full" and self.selected.size:
            Fs = (F[:, self.selected] - self.mu["F"][self.selected]) / self.sd["F"][self.selected]
            cols.append(Fs)
        return np.hstack(cols)

    def score(self, C, M, F, which: str = "full") -> np.ndarray:
        """Linear predictor of the 'full' (with selected features) or 'base' model."""
        C, M, F = _as2d(C), _as2d(M), _as2d(F)
        coef = self.coef_full if which == "full" else self.coef_base
        return self._design(C, M, F, which) @ coef


def _as2d(a) -> np.ndarray:
    a = np.asarray(a, float)
    if a.ndim == 1:
        a = a[:, None]
    return a


def _standardise_stats(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = A.mean(axis=0) if A.shape[1] else np.zeros(0)
    sd = A.std(axis=0) if A.shape[1] else np.ones(0)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


def fit_pipeline(
    C: np.ndarray,
    M: np.ndarray,
    F: np.ndarray,
    y: np.ndarray,
    sets: np.ndarray,
    config: PipelineConfig = PipelineConfig(),
    rng: np.random.Generator | None = None,
) -> FittedPipeline:
    """Run the whole discovery pipeline on one data set.

    Parameters
    ----------
    C : covariates forced into every model (matching factors, confounders), n x c.
    M : fixed markers always in both final models (e.g. CA 19-9), n x m (m may be 0).
    F : candidate features (e.g. metabolites), n x p.
    y : 1 = future case, 0 = control.
    sets : matched-set identifiers (bootstrap and CV resample whole sets).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    C, M, F = _as2d(C), _as2d(M), _as2d(F)
    y = np.asarray(y, float)
    sets = np.asarray(sets)
    if not (C.shape[0] == M.shape[0] == F.shape[0] == y.size == sets.size):
        raise ValueError("C, M, F, y and sets must have the same number of rows")
    if np.isnan(C).any() or np.isnan(M).any() or np.isnan(F).any():
        raise ValueError("missing values: impute before calling fit_pipeline")
    if len(np.unique(y)) < 2:
        raise ValueError("y must contain both cases and controls")
    mu, sd = {}, {}
    mu["C"], sd["C"] = _standardise_stats(C)
    mu["M"], sd["M"] = _standardise_stats(M)
    mu["F"], sd["F"] = _standardise_stats(F)
    Cs = (C - mu["C"]) / sd["C"]
    Ms = (M - mu["M"]) / sd["M"] if M.shape[1] else M
    Fs = (F - mu["F"]) / sd["F"]
    base = np.hstack([np.ones((y.size, 1)), Cs, Ms])

    _, p = score_screen(np.hstack([np.ones((y.size, 1)), Cs]), Fs, y)
    screened = np.flatnonzero(p < config.alpha)
    freq = np.zeros(F.shape[1])
    selected = np.array([], dtype=int)
    lam = float("nan")
    if screened.size:
        X = np.hstack([base, Fs[:, screened]])
        pen = np.r_[np.zeros(base.shape[1], bool), np.ones(screened.size, bool)]
        lam = cv_lambda(X, y, pen, sets, n_lambda=config.n_lambda, n_folds=config.cv_folds, rng=rng,
                         rule=config.lambda_rule)
        ug = np.unique(sets)
        index = {g: np.flatnonzero(sets == g) for g in ug}
        counts = np.zeros(screened.size)
        b0 = None
        for _ in range(config.stability_boot):
            pick = rng.choice(ug, size=ug.size, replace=True)
            rows = np.concatenate([index[g] for g in pick])
            if len(np.unique(y[rows])) < 2:
                continue
            b = fit_l1_logistic(X[rows], y[rows], lam, pen, beta0=b0)
            b0 = b
            counts += np.abs(b[pen]) > 1e-8
        freq[screened] = counts / config.stability_boot
        keep = screened[freq[screened] >= config.stability]
        if config.max_selected is not None and keep.size > config.max_selected:
            keep = keep[np.argsort(-freq[keep])[: config.max_selected]]
        selected = np.sort(keep)
    full = np.hstack([base, Fs[:, selected]]) if selected.size else base
    coef_full = fit_logistic(full, y).coef
    coef_base = fit_logistic(base, y).coef
    return FittedPipeline(screened, selected, freq, lam, mu, sd, coef_full, coef_base)

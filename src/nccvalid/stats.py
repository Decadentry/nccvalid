"""Core statistics: logistic fits, score screening, conditional logit, AUC tests.

All functions take plain NumPy arrays so they can be reused outside the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "LogitFit",
    "fit_logistic",
    "score_screen",
    "fit_conditional_logit",
    "auc",
    "matched_auc",
    "delong_test",
    "lr_test",
    "bh_fdr",
]


@dataclass
class LogitFit:
    """Result of a (penalty-free) logistic regression fit."""

    coef: np.ndarray
    se: np.ndarray
    loglik: float
    converged: bool

    def linear_predictor(self, X: np.ndarray) -> np.ndarray:
        """Return X @ coef (X must already contain an intercept column if one was fitted)."""
        return np.asarray(X, float) @ self.coef


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit_logistic(
    X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-10, ridge: float = 1e-8
) -> LogitFit:
    """Unpenalised logistic regression by Newton-Raphson (IRLS).

    ``X`` is used as given: add an intercept column yourself. A tiny ridge keeps the
    Hessian invertible under quasi-separation; standard errors come from the inverse Hessian.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2-D with one row per outcome")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must be 0/1")
    beta = np.zeros(X.shape[1])
    converged = False
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = _sigmoid(eta)
        w = p * (1 - p)
        grad = X.T @ (y - p) - ridge * beta
        H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    eta = np.clip(X @ beta, -30, 30)
    p = _sigmoid(eta)
    w = p * (1 - p)
    H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
    cov = np.linalg.inv(H)
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    ll = float(np.sum(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    return LogitFit(beta, np.sqrt(np.clip(np.diag(cov), 0, None)), ll, converged)


def score_screen(C: np.ndarray, F: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score test of each column of ``F`` added to a logistic model with covariates ``C``.

    ``C`` must include an intercept column. Returns (z statistics, two-sided p values).
    The score test needs only the covariate-only fit, so screening hundreds of features is
    one matrix product. It is asymptotically equivalent to the Wald test of the same model.
    """
    C = np.asarray(C, float)
    F = np.asarray(F, float)
    y = np.asarray(y, float)
    fit = fit_logistic(C, y)
    p = _sigmoid(np.clip(C @ fit.coef, -30, 30))
    w = p * (1 - p)
    U = F.T @ (y - p)
    CtWC = (C * w[:, None]).T @ C
    CtWF = (C * w[:, None]).T @ F
    var = np.einsum("ij,ij->j", F * w[:, None], F) - np.einsum(
        "ij,ij->j", CtWF, np.linalg.solve(CtWC, CtWF)
    )
    var = np.clip(var, 1e-12, None)
    z = U / np.sqrt(var)
    return z, 2 * stats.norm.sf(np.abs(z))


def fit_conditional_logit(
    X: np.ndarray, y: np.ndarray, sets: np.ndarray, max_iter: int = 100, tol: float = 1e-10
) -> LogitFit:
    """Conditional logistic regression for matched sets with exactly one case each (1:M).

    No intercept (it cancels within sets). Variables constant within every set are not
    identifiable: drop them first (their coefficient does not converge).
    """
    X = np.asarray(X, float)
    if not np.isin(np.asarray(y), (0, 1)).all():
        raise ValueError("y must be 0/1")
    y = np.asarray(y, int)
    sets = np.asarray(sets)
    groups = []
    for s in np.unique(sets):
        idx = np.flatnonzero(sets == s)
        if y[idx].sum() != 1:
            raise ValueError(f"matched set {s!r} must contain exactly one case")
        if idx.size < 2:
            continue
        groups.append((idx, idx[np.argmax(y[idx])]))
    beta = np.zeros(X.shape[1])
    converged = False

    def _deriv(b):
        ll, g, H = 0.0, np.zeros_like(b), np.zeros((b.size, b.size))
        for idx, case in groups:
            Xi = X[idx]
            e = Xi @ b
            e = e - e.max()
            pr = np.exp(e) / np.exp(e).sum()
            xbar = pr @ Xi
            ll += float((X[case] @ b) - (Xi @ b).max() - np.log(np.exp(e).sum()))
            g += X[case] - xbar
            d = Xi - xbar
            H += (d * pr[:, None]).T @ d
        return ll, g, H

    for _ in range(max_iter):
        _, g, H = _deriv(beta)
        step = np.linalg.solve(H + 1e-8 * np.eye(beta.size), g)
        beta += step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    ll, _, H = _deriv(beta)
    cov = np.linalg.inv(H + 1e-8 * np.eye(beta.size))
    return LogitFit(beta, np.sqrt(np.clip(np.diag(cov), 0, None)), ll, converged)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney form; ties count one half)."""
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("need at least one case and one control")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def matched_auc(y: np.ndarray, score: np.ndarray, sets: np.ndarray) -> float:
    """Within-set concordance: share of (case, own control) comparisons the case wins.

    This is the discrimination a conditional (matched) analysis can claim; matching factors
    cannot contribute to it. Ties count one half.
    """
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    sets = np.asarray(sets)
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    order = np.argsort(sets, kind="stable")
    ys, ss, gs = y[order], s[order], sets[order]
    cuts = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    num = den = 0.0
    for yi, si in zip(np.split(ys, cuts), np.split(ss, cuts), strict=True):
        cs, ct = si[yi == 1], si[yi == 0]
        if cs.size == 0 or ct.size == 0:
            continue
        diff = cs[:, None] - ct[None, :]
        num += float((diff > 0).sum() + 0.5 * (diff == 0).sum())
        den += diff.size
    if den == 0:
        raise ValueError("no matched set contains both a case and a control")
    return num / den


def _placements(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, n = pos.size, neg.size
    allr = stats.rankdata(np.concatenate([pos, neg]))
    rp = stats.rankdata(pos)
    rn = stats.rankdata(neg)
    v10 = (allr[:m] - rp) / n
    v01 = 1.0 - (allr[m:] - rn) / m
    return v10, v01


def delong_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """DeLong et al. (1988) test of two correlated AUCs on the same subjects."""
    y = np.asarray(y, int)
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    if m < 2 or n < 2:
        raise ValueError("DeLong test needs at least 2 cases and 2 controls")
    if not (np.isfinite(s1).all() and np.isfinite(s2).all()):
        raise ValueError("scores must be finite")
    v10a, v01a = _placements(s1[pos], s1[neg])
    v10b, v01b = _placements(s2[pos], s2[neg])
    a1, a2 = v10a.mean(), v10b.mean()
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    S = s10 / m + s01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if not np.isfinite(var):
        raise ValueError("DeLong variance is not finite")
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return {"auc1": float(a1), "auc2": float(a2), "diff": float(a1 - a2), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def lr_test(ll_full: float, ll_reduced: float, df: int) -> float:
    """Likelihood-ratio test p value."""
    if df <= 0:
        raise ValueError("df must be positive")
    return float(stats.chi2.sf(max(0.0, 2 * (ll_full - ll_reduced)), df))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values (q values); NaN inputs stay NaN and are not counted."""
    p = np.asarray(p, float)
    out = np.full(p.size, np.nan)
    ok = np.isfinite(p)
    pf = p[ok]
    n = pf.size
    if n == 0:
        return out
    order = np.argsort(pf)
    q = pf[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.clip(q, 0, 1)
    out[ok] = res
    return out

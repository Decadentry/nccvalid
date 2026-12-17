"""L1-penalised logistic regression with unpenalised (forced) columns.

A small FISTA solver: enough for tens of candidate features after screening, and it lets
matching factors and covariates enter unpenalised (like glmnet's ``penalty.factor = 0``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["fit_l1_logistic", "lambda_max", "cv_lambda"]


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit_l1_logistic(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    penalized: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-6,
    beta0: np.ndarray | None = None,
) -> np.ndarray:
    """Minimise mean logistic loss + lam * sum |beta_j| over penalised j.

    ``X`` should include an intercept column (left unpenalised). Columns should be
    standardised by the caller so that one ``lam`` treats them alike.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    pen = np.asarray(penalized, bool)
    n = X.shape[0]
    L = 0.25 * np.linalg.norm(X, 2) ** 2 / n + 1e-12
    t = 1.0 / L
    beta = np.zeros(X.shape[1]) if beta0 is None else np.array(beta0, float)
    z = beta.copy()
    k = 1.0
    for _ in range(max_iter):
        g = X.T @ (_sigmoid(np.clip(X @ z, -30, 30)) - y) / n
        b_new = z - t * g
        b_new[pen] = np.sign(b_new[pen]) * np.maximum(np.abs(b_new[pen]) - t * lam, 0.0)
        k_new = (1 + np.sqrt(1 + 4 * k * k)) / 2
        z = b_new + ((k - 1) / k_new) * (b_new - beta)
        if np.max(np.abs(b_new - beta)) < tol:
            beta = b_new
            break
        beta, k = b_new, k_new
    return beta


def lambda_max(X: np.ndarray, y: np.ndarray, penalized: np.ndarray) -> float:
    """Smallest lambda that sets every penalised coefficient to zero."""
    from .stats import fit_logistic

    pen = np.asarray(penalized, bool)
    fit = fit_logistic(X[:, ~pen], y)
    p = _sigmoid(np.clip(X[:, ~pen] @ fit.coef, -30, 30))
    return float(np.max(np.abs(X[:, pen].T @ (y - p))) / X.shape[0]) if pen.any() else 0.0


def cv_lambda(
    X: np.ndarray,
    y: np.ndarray,
    penalized: np.ndarray,
    groups: np.ndarray,
    n_lambda: int = 20,
    n_folds: int = 5,
    rng: np.random.Generator | None = None,
    rule: str = "1se",
) -> float:
    """Pick lambda by grouped K-fold cross-validated deviance.

    ``rule='min'`` takes the lambda with the lowest deviance (glmnet ``lambda.min``);
    ``rule='1se'`` the largest lambda within one standard error of it (``lambda.1se``).
    Matched sets stay together in a fold.
    """
    if rule not in ("min", "1se"):
        raise ValueError("rule must be 'min' or '1se'")
    rng = np.random.default_rng(0) if rng is None else rng
    pen = np.asarray(penalized, bool)
    if not pen.any():
        return 0.0
    lmax = lambda_max(X, y, pen)
    lams = lmax * np.logspace(0, -2, n_lambda)
    ug = np.unique(groups)
    fold_of = dict(zip(ug, rng.permutation(np.arange(ug.size) % n_folds), strict=True))
    folds = np.array([fold_of[g] for g in groups])
    dev = np.zeros((n_folds, n_lambda))
    nte = np.zeros(n_folds)
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        b = None
        for i, lam in enumerate(lams):
            b = fit_l1_logistic(X[tr], y[tr], lam, pen, beta0=b)
            p = np.clip(_sigmoid(np.clip(X[te] @ b, -30, 30)), 1e-12, 1 - 1e-12)
            dev[f, i] = -2 * np.mean(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
        nte[f] = te.sum()
    ok = nte > 0
    dev, w = dev[ok], nte[ok] / nte[ok].sum()
    mean = w @ dev
    i_min = int(np.argmin(mean))
    if rule == "min" or dev.shape[0] < 2:
        return float(lams[i_min])
    se = np.sqrt((w @ (dev - mean) ** 2) / (dev.shape[0] - 1))
    ok_l = np.flatnonzero(mean <= mean[i_min] + se[i_min])
    return float(lams[ok_l.min()])

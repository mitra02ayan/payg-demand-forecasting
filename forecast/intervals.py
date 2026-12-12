"""Turn a mean forecast into a full distribution, with the spread fitted so that stockouts are
treated as censored observations."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

MAX_K = 50.0  # above this a negative binomial is practically Poisson; capping keeps the fit stable


def nb_params(mu: np.ndarray, k: float) -> tuple[float, np.ndarray]:
    mu = np.maximum(mu, 1e-6)
    return k, k / (k + mu)


def fit_nb(mu: np.ndarray, y: np.ndarray, censored: np.ndarray | None = None) -> tuple[float, float]:
    """Fit a mean multiplier m and dispersion k so that y ~ NB(mean m*mu, shape k), by maximum likelihood.

    Where censored is True, y is a floor (the shelf ran empty): the likelihood is P(D >= y) instead of P(D = y).
    """
    cen = np.zeros(len(y), dtype=bool) if censored is None else censored
    y = y.astype(int)

    def nll(theta: np.ndarray) -> float:
        m, k = np.exp(theta)
        n, p = nb_params(m * mu, k)
        ll = np.where(cen, nbinom.logsf(y - 1, n, p), nbinom.logpmf(y, n, p))
        return -float(np.sum(ll))

    res = minimize(nll, x0=np.array([0.0, np.log(3.0)]), method="L-BFGS-B",
                   bounds=[(np.log(0.5), np.log(2.0)), (np.log(0.2), np.log(MAX_K))],
                   options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 500})
    m, k = np.exp(res.x)
    return float(m), float(k)


def quantiles(mu: np.ndarray, levels: list[float], m: float = 1.0, k: float | None = None) -> np.ndarray:
    """Quantiles of shape (len(levels), len(mu)). k=None means Poisson."""
    mean = np.maximum(m * mu, 1e-6)
    if k is None:
        return np.stack([poisson.ppf(q, mean) for q in levels])
    n, p = nb_params(mean, k)
    return np.stack([nbinom.ppf(q, n, p) for q in levels])


def sample(mu: np.ndarray, n_draws: int, rng: np.random.Generator, m: float = 1.0, k: float | None = None):
    mean = np.maximum(m * mu, 1e-6)
    if k is None:
        return rng.poisson(mean, size=(n_draws, len(mu)))
    n, p = nb_params(mean, k)
    return rng.negative_binomial(n, p, size=(n_draws, len(mu)))


def pinball(q: np.ndarray, y: np.ndarray, level: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(level * d, (level - 1) * d)))

"""Baseline forecasts. Each returns an array of shape (origins, horizon, series) built only
from sales recorded up to each origin."""

from __future__ import annotations

import warnings

import numpy as np

from forecast.core import HORIZON, Panel, origins

SEASON = 52


def _ma(sales: np.ndarray, t: int, window: int) -> np.ndarray:
    block = sales[max(0, t - window + 1) : t + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(block, axis=0)


def naive(panel: Panel, horizon: int = HORIZON) -> np.ndarray:
    orgs = origins(panel.n_weeks)
    return np.stack([np.repeat(panel.sales[t][None, :], horizon, 0) for t in orgs])


def moving_average(panel: Panel, window: int = 8, horizon: int = HORIZON) -> np.ndarray:
    orgs = origins(panel.n_weeks)
    return np.stack([np.repeat(_ma(panel.sales, t, window)[None, :], horizon, 0) for t in orgs])


def seasonal_naive(panel: Panel, horizon: int = HORIZON, fallback_window: int = 8) -> np.ndarray:
    """Same week last year, scaled by the change in level over the last 8 weeks vs a year earlier.
    Falls back to the moving average where the shop has no history a year back."""
    orgs = origins(panel.n_weeks)
    out = []
    for t in orgs:
        ma_now = _ma(panel.sales, t, fallback_window)
        ma_then = _ma(panel.sales, t - SEASON, fallback_window) if t - SEASON >= 0 else np.full_like(ma_now, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            level = np.where(ma_then > 0, ma_now / ma_then, 1.0)
        level = np.clip(np.nan_to_num(level, nan=1.0), 0.5, 2.0)
        rows = []
        for h in range(1, horizon + 1):
            ly = panel.sales[t + h - SEASON] if t + h - SEASON >= 0 else np.full_like(ma_now, np.nan)
            f = ly * level
            rows.append(np.where(np.isnan(f), ma_now, f))
        out.append(np.stack(rows))
    return np.stack(out)


def croston_sba(panel: Panel, alpha: float = 0.1, horizon: int = HORIZON) -> np.ndarray:
    """Croston's method with the Syntetos-Boylan bias correction, for intermittent series.
    Smooths non-zero demand size and the interval between non-zero weeks separately."""
    S = panel.sales.shape[1]
    z = np.full(S, np.nan)  # smoothed size
    p = np.full(S, np.nan)  # smoothed interval
    q = np.ones(S)  # weeks since last non-zero
    states = np.full((panel.n_weeks, S), np.nan)
    for w in range(panel.n_weeks):
        x = panel.sales[w]
        live = ~np.isnan(x)
        nz = live & (x > 0)
        first = nz & np.isnan(z)
        z = np.where(first, x, z)
        p = np.where(first, q, p)
        upd = nz & ~first
        z = np.where(upd, z + alpha * (x - z), z)
        p = np.where(upd, p + alpha * (q - p), p)
        q = np.where(nz, 1, np.where(live, q + 1, q))
        states[w] = np.where(np.isnan(z), 0.0, (1 - alpha / 2) * z / p)
    orgs = origins(panel.n_weeks)
    return np.stack([np.repeat(states[t][None, :], horizon, 0) for t in orgs])


def oracle(panel: Panel, horizon: int = HORIZON) -> np.ndarray:
    """Not a real forecast: the simulator's expected demand. Shows the noise floor no model can beat."""
    orgs = origins(panel.n_weeks)
    S = panel.sales.shape[1]
    out = np.zeros((len(orgs), horizon, S))
    for oi, t in enumerate(orgs):
        for h in range(1, horizon + 1):
            if t + h < panel.n_weeks:
                out[oi, h - 1] = panel.expected[t + h]
    return out


BASELINES = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average_8": moving_average,
    "croston_sba": croston_sba,
}

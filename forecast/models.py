"""Exponential smoothing and a global gradient-boosting model, trained on a chosen history."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from forecast.core import HORIZON, Panel, origins
from forecast.features import FEATURES, STATIC_CATS, censored_mean, make_features

TRAIN_START = 12  # first origin with enough history for the lag features
TRAIN_STEP = 2  # training origins every 2 weeks
REFIT_EVERY = 3  # refit the model every 3 test origins (12 weeks)
SES_GRID = (0.05, 0.1, 0.2, 0.3, 0.5)
TUNE_WEEKS = (52, 103)  # weeks used to pick smoothing parameters, all before the test year


def ses_levels(hist: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Level after each week, per series. alpha has shape (series,)."""
    W, S = hist.shape
    level = np.full(S, np.nan)
    out = np.full((W, S), np.nan)
    for w in range(W):
        x = hist[w]
        live = ~np.isnan(x)
        start = live & np.isnan(level)
        level = np.where(start, x, level)
        upd = live & ~start
        level = np.where(upd, level + alpha * (x - level), level)
        out[w] = level
    return out


def tune_ses(panel: Panel, hist: np.ndarray, product_codes: np.ndarray) -> np.ndarray:
    """Pick one smoothing weight per product by one-step squared error on the tuning weeks."""
    lo, hi = TUNE_WEEKS
    best = np.zeros(hist.shape[1])
    for p in np.unique(product_codes):
        cols = product_codes == p
        errs = []
        for a in SES_GRID:
            lv = ses_levels(hist[:, cols], np.full(cols.sum(), a))
            e = (lv[lo - 1 : hi - 1] - hist[lo:hi, cols]) ** 2
            errs.append(np.nanmean(e))
        best[cols] = SES_GRID[int(np.argmin(errs))]
    return best


def ses_forecast(panel: Panel, hist: np.ndarray, alpha: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    lv = ses_levels(hist, alpha)
    return np.stack([np.repeat(np.nan_to_num(lv[t])[None, :], horizon, 0) for t in origins(panel.n_weeks)])


def _model() -> HistGradientBoostingRegressor:
    cats = [FEATURES.index(c) for c in STATIC_CATS]
    mask = np.zeros(len(FEATURES), dtype=bool)
    mask[cats] = True
    return HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=1.0,
        categorical_features=mask,
        random_state=0,
    )


def feature_bank(
    panel: Panel, ctx: dict, hist: np.ndarray, horizon: int = HORIZON
) -> dict[tuple[int, int], pd.DataFrame]:
    """Features for every training and test (origin, horizon) pair."""
    test = origins(panel.n_weeks)
    train = list(range(TRAIN_START, test[-1], TRAIN_STEP))
    bank = {}
    for t in sorted(set(train) | set(test)):
        for h in range(1, horizon + 1):
            if t + h < panel.n_weeks:
                bank[(t, h)] = make_features(panel, ctx, hist, t, h)
    return bank


def gbm_forecast(
    panel: Panel,
    bank: dict[tuple[int, int], pd.DataFrame],
    target: np.ndarray,
    drop_stockout_targets: bool = False,
    em_iters: int = 0,
    horizon: int = HORIZON,
    at: list[int] | None = None,
) -> tuple[np.ndarray, HistGradientBoostingRegressor]:
    """Train on rows whose target week is at or before the origin; refit every REFIT_EVERY origins.

    em_iters > 0 treats sales in stockout weeks as censored: fit, replace those targets with the expected
    demand given that demand was at least the units sold (under the model's own mean), and refit.
    `at` overrides the forecast origins (default: the test origins); they must be in the bank.
    """
    test = origins(panel.n_weeks) if at is None else at
    train_keys = [k for k in bank if (k[0] - TRAIN_START) % TRAIN_STEP == 0]
    out = np.zeros((len(test), horizon, panel.sales.shape[1]))
    model = None
    for oi, t in enumerate(test):
        if oi % REFIT_EVERY == 0:
            rows = [bank[k] for k in train_keys if k[0] + k[1] <= t]
            X = pd.concat(rows, ignore_index=True)
            y = target[X["week"].to_numpy(), X["series"].to_numpy()]
            keep = ~np.isnan(y)
            if drop_stockout_targets:
                keep &= ~panel.stockout[X["week"].to_numpy(), X["series"].to_numpy()]
            Xk, yk = X.loc[keep, FEATURES], y[keep]
            model = _model().fit(Xk, yk)
            if em_iters:
                w, sr = X["week"].to_numpy()[keep], X["series"].to_numpy()[keep]
                flag = panel.stockout[w, sr]
                sold = panel.sales[w, sr][flag]
                for _ in range(em_iters):
                    mu = np.maximum(model.predict(Xk[flag]), 1e-3)
                    yk = y[keep].copy()
                    yk[flag] = censored_mean(sold, mu)
                    model = _model().fit(Xk, yk)
        for h in range(1, horizon + 1):
            if (t, h) not in bank:
                continue
            Xt = bank[(t, h)]
            out[oi, h - 1, Xt["series"].to_numpy()] = model.predict(Xt[FEATURES])
    return out, model

"""Features for the global model, and a stockout correction for the sales history.

Everything built for origin t uses sales and stockout flags up to week t, plus
things planned ahead of time for the target week (promotions, prices, calendar).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import poisson

from analysis.common import read
from forecast.core import Panel

STATIC_CATS = ["product", "country", "size"]
LOOKBACK = 8


def _nanmean(a: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def context(panel: Panel) -> dict[str, np.ndarray]:
    """Known-in-advance arrays of shape (weeks, series), and static codes of shape (series,)."""
    s = panel.series
    cal = read("calendar").set_index(["country", "week_start"])
    prices = read("prices").pivot(index="week_start", columns="product_id", values="price").reindex(panel.weeks)
    base = prices.iloc[0]
    out: dict[str, np.ndarray] = {}
    for flag in ("harvest", "school_fees", "holiday"):
        per_country = {c: cal.loc[c][flag].reindex(panel.weeks).to_numpy(dtype=float) for c in s["country"].unique()}
        out[flag] = np.stack([per_country[c] for c in s["country"]], axis=1)
    out["price_index"] = (prices / base)[s["product_id"]].to_numpy()
    woy = 2 * np.pi * (panel.weeks.isocalendar().week.to_numpy(dtype=float) - 1) / 52
    out["woy_sin"] = np.repeat(np.sin(woy)[:, None], len(s), 1)
    out["woy_cos"] = np.repeat(np.cos(woy)[:, None], len(s), 1)
    out["product"] = pd.Categorical(s["product_id"]).codes.astype(float)
    out["country"] = pd.Categorical(s["country"]).codes.astype(float)
    out["size"] = pd.Categorical(s["size_band"], categories=["small", "medium", "large"]).codes.astype(float)
    out["urban"] = s["urban"].to_numpy(dtype=float)
    out["open_week"] = ((s["open_week_start"] - panel.weeks[0]).dt.days // 7).to_numpy()
    out["area"] = pd.Categorical(s["area"]).codes
    out["product_codes"] = pd.Categorical(s["product_id"]).codes
    return out


def corrected_history(panel: Panel) -> np.ndarray:
    """Replace sales in stockout weeks with an estimate of true demand.

    In a week that ended with an empty shelf, demand was at least the units sold. If demand is
    roughly Poisson with mean mu, its expected value given D >= c is mu * P(D >= c-1) / P(D >= c).
    mu comes from the average of the previous 8 weeks without a stockout, so week w uses only
    data up to week w. Weeks without a stockout keep their sales.
    """
    sales, flag = panel.sales, panel.stockout
    W, S = sales.shape
    clean = np.where(flag, np.nan, sales)
    out = sales.copy()
    for w in range(W):
        if not flag[w].any():
            continue
        prior = clean[max(0, w - LOOKBACK) : w]
        mu = _nanmean(prior) if len(prior) else np.full(S, np.nan)
        cols = np.flatnonzero(flag[w] & ~np.isnan(sales[w]))
        c = sales[w, cols]
        m = mu[cols]
        m = np.where(np.isnan(m) | (m <= 0), np.maximum(c, 0.5), m)
        num = poisson.sf(c - 2, m)
        den = poisson.sf(c - 1, m)
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.where(den > 1e-12, m * num / den, c + 1)
        out[w, cols] = np.maximum(c, est)
    return out


FEATURES = [
    "h", "lag1", "lag2", "lag3", "lag4", "ma4", "ma8", "ma26", "zero_share8", "stockouts8", "last_year",
    "level_vs_last_year", "area_ma8", "product_ma8", "age", "promo", "harvest", "school_fees", "holiday",
    "price_change", "woy_sin", "woy_cos", "product", "country", "size", "urban",
]


def make_features(panel: Panel, ctx: dict, hist: np.ndarray, t: int, h: int) -> pd.DataFrame:
    """One row per series open at both t and t+h: features known at origin t for target week t+h."""
    w = t + h
    ok = panel.open_mask[t] & panel.open_mask[w]
    cols = np.flatnonzero(ok)
    H = hist[: t + 1]

    def lag(k: int) -> np.ndarray:
        return H[t - k + 1] if t - k + 1 >= 0 else np.full(H.shape[1], np.nan)

    ma = {n: _nanmean(H[max(0, t - n + 1) :]) for n in (4, 8, 26)}
    recent = H[max(0, t - 7) :]
    zero8 = _nanmean(np.where(np.isnan(recent), np.nan, (recent == 0).astype(float)))
    stock8 = panel.stockout[max(0, t - 7) : t + 1].sum(0).astype(float)
    ly_lo, ly_hi = w - 53, w - 50
    last_year = _nanmean(H[max(0, ly_lo) : ly_hi + 1]) if ly_hi >= 0 and ly_hi <= t else np.full(H.shape[1], np.nan)
    if t - 52 >= 0:
        ma8_ly = _nanmean(H[max(0, t - 52 - 7) : t - 52 + 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            level_ly = np.where(ma8_ly > 0, ma[8] / ma8_ly, np.nan)
    else:
        level_ly = np.full(H.shape[1], np.nan)

    # Pooled levels: the same product across the area, and across all shops.
    area, prod = ctx["area"], ctx["product_codes"]
    key = area * 100 + prod
    ma8 = np.nan_to_num(ma[8])
    live = ~np.isnan(ma[8])
    sums = pd.Series(ma8 * live).groupby(key).transform("sum").to_numpy()
    counts = pd.Series(live.astype(float)).groupby(key).transform("sum").to_numpy()
    area_ma8 = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    psum = pd.Series(ma8 * live).groupby(prod).transform("sum").to_numpy()
    pcnt = pd.Series(live.astype(float)).groupby(prod).transform("sum").to_numpy()
    product_ma8 = psum / np.maximum(pcnt, 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        price_change = ctx["price_index"][w] / ctx["price_index"][t]
    f = {
        "h": np.full(len(cols), h, dtype=float),
        "lag1": lag(1)[cols], "lag2": lag(2)[cols], "lag3": lag(3)[cols], "lag4": lag(4)[cols],
        "ma4": ma[4][cols], "ma8": ma[8][cols], "ma26": ma[26][cols],
        "zero_share8": zero8[cols], "stockouts8": stock8[cols],
        "last_year": last_year[cols], "level_vs_last_year": level_ly[cols],
        "area_ma8": area_ma8[cols], "product_ma8": product_ma8[cols],
        "age": (w - ctx["open_week"])[cols].astype(float),
        "promo": panel.promo[w, cols].astype(float),
        "harvest": ctx["harvest"][w, cols], "school_fees": ctx["school_fees"][w, cols],
        "holiday": ctx["holiday"][w, cols], "price_change": price_change[cols],
        "woy_sin": ctx["woy_sin"][w, cols], "woy_cos": ctx["woy_cos"][w, cols],
        "product": ctx["product"][cols], "country": ctx["country"][cols], "size": ctx["size"][cols],
        "urban": ctx["urban"][cols],
    }
    df = pd.DataFrame(f, columns=FEATURES).astype("float32")
    df["series"] = cols
    df["origin"] = t
    df["week"] = w
    return df


def censored_mean(c: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """E[D | D >= c] for D ~ Poisson(mu): the expected demand in a week where c units sold and the shelf
    ran empty. Never below c."""
    c = c.astype(int)
    if len(c) == 0:
        return np.zeros(0)
    d = np.arange(int(c.max()) + 1)[:, None]
    pmf = poisson.pmf(d, mu[None, :])
    below = d < c[None, :]
    p_below = (pmf * below).sum(0)
    m_below = (pmf * d * below).sum(0)
    tail = 1 - p_below
    est = np.where(tail > 1e-9, (mu - m_below) / np.maximum(tail, 1e-9), c + 1)
    return np.maximum(est, c)

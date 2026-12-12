"""Backtesting framework: wide panels, rolling origins, scoring against true demand.

A forecast made at origin t may use anything recorded up to and including week t
(sales, stockout flags) plus things planned in advance (promotions, prices, calendar).
It forecasts weeks t+1 ... t+H and is scored against true demand, which the
business never sees but the simulator keeps.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis.common import load_panel

HORIZON = 4
TEST_WEEKS = 52
ORIGIN_STEP = 4


@dataclass
class Panel:
    """Week x series matrices. NaN where a shop was not open yet."""

    weeks: pd.DatetimeIndex
    series: pd.DataFrame  # one row per series: shop_id, product_id, shop attributes
    sales: np.ndarray
    demand: np.ndarray
    expected: np.ndarray
    stockout: np.ndarray  # bool; False before opening
    promo: np.ndarray  # bool, known in advance
    open_mask: np.ndarray  # bool

    @property
    def n_weeks(self) -> int:
        return len(self.weeks)


def build_panel(long: pd.DataFrame | None = None) -> Panel:
    long = load_panel() if long is None else long
    weeks = pd.DatetimeIndex(sorted(long["week_start"].unique()))
    series = (
        long[["shop_id", "product_id", "country", "region", "area", "urban", "size_band", "open_week_start"]]
        .drop_duplicates(["shop_id", "product_id"])
        .sort_values(["shop_id", "product_id"])
        .reset_index(drop=True)
    )
    idx = pd.MultiIndex.from_frame(series[["shop_id", "product_id"]])

    def wide(col: str, fill=np.nan) -> np.ndarray:
        w = long.pivot_table(index="week_start", columns=["shop_id", "product_id"], values=col, aggfunc="first")
        return w.reindex(index=weeks, columns=idx).to_numpy(dtype=float, na_value=fill)

    open_mask = ~np.isnan(wide("sales_units"))
    return Panel(
        weeks=weeks,
        series=series,
        sales=wide("sales_units"),
        demand=wide("true_demand"),
        expected=wide("expected_demand"),
        stockout=np.nan_to_num(wide("stockout", 0.0)).astype(bool),
        promo=np.nan_to_num(wide("promo", 0.0)).astype(bool),
        open_mask=open_mask,
    )


def origins(n_weeks: int, test_weeks: int = TEST_WEEKS, step: int = ORIGIN_STEP) -> list[int]:
    """Origins t (index of the last observed week) so that targets cover the last `test_weeks` weeks."""
    first = n_weeks - test_weeks - 1
    return list(range(first, n_weeks - 1, step))


def to_long(panel: Panel, forecasts: dict[str, np.ndarray], horizon: int = HORIZON) -> pd.DataFrame:
    """Stack forecasts of shape (origins, horizon, series) into a scored long table."""
    orgs = origins(panel.n_weeks)
    rows = []
    for name, f in forecasts.items():
        assert f.shape == (len(orgs), horizon, panel.sales.shape[1]), name
    for oi, t in enumerate(orgs):
        for h in range(1, horizon + 1):
            w = t + h
            if w >= panel.n_weeks:
                continue
            ok = panel.open_mask[w] & panel.open_mask[t]
            cols = np.flatnonzero(ok)
            block = {
                "origin": t,
                "h": h,
                "week": w,
                "series": cols,
                "demand": panel.demand[w, cols],
                "sales": panel.sales[w, cols],
                "stockout": panel.stockout[w, cols],
            }
            for name, f in forecasts.items():
                block[name] = f[oi, h - 1, cols]
            rows.append(pd.DataFrame(block))
    out = pd.concat(rows, ignore_index=True)
    out = out.merge(panel.series[["shop_id", "product_id"]], left_on="series", right_index=True)
    return out


def wape(forecast: np.ndarray, actual: np.ndarray) -> float:
    return float(np.abs(forecast - actual).sum() / actual.sum())


def bias(forecast: np.ndarray, actual: np.ndarray) -> float:
    return float(forecast.sum() / actual.sum() - 1)


def mase(df: pd.DataFrame, method: str, scale: pd.Series, target: str = "demand") -> float:
    """Mean over series of MAE / in-sample naive MAE (series with zero scale are skipped)."""
    mae = (df[method] - df[target]).abs().groupby(df["series"]).mean()
    s = scale.reindex(mae.index)
    ok = s > 0
    return float((mae[ok] / s[ok]).mean())


def naive_scale(panel: Panel, upto: int) -> pd.Series:
    """In-sample MAE of the one-week naive forecast on sales, per series, up to week `upto`."""
    s = panel.sales[: upto + 1]
    d = np.abs(np.diff(s, axis=0))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.Series(np.nanmean(d, axis=0))


def bootstrap_wape_diff(
    df: pd.DataFrame, a: str, b: str, target: str = "demand", n_boot: int = 1000, seed: int = 7
) -> tuple[float, float, float]:
    """WAPE(a) - WAPE(b) with a 95% interval, resampling shops (errors within a shop are correlated)."""
    shops = df["shop_id"].to_numpy()
    g = pd.DataFrame(
        {
            "ea": (df[a] - df[target]).abs(),
            "eb": (df[b] - df[target]).abs(),
            "y": df[target],
            "shop": shops,
        }
    ).groupby("shop")[["ea", "eb", "y"]].sum()
    arr = g.to_numpy()
    point = (arr[:, 0].sum() - arr[:, 1].sum()) / arr[:, 2].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    s = arr[idx].sum(axis=1)
    diffs = (s[:, 0] - s[:, 1]) / s[:, 2]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def bootstrap_bias(df: pd.DataFrame, a: str, target: str = "demand", n_boot: int = 1000, seed: int = 7):
    """Bias of method a with a 95% interval, resampling shops."""
    g = df.groupby("shop_id")[[a, target]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    s = g[idx].sum(axis=1)
    b = s[:, 0] / s[:, 1] - 1
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(g[:, 0].sum() / g[:, 1].sum() - 1), float(lo), float(hi)

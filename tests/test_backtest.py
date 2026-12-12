"""Backtest framework: no look-ahead, correct metrics, and the baseline findings."""

import numpy as np
import pandas as pd

from analysis.common import DOCS
from forecast.baselines import BASELINES
from forecast.core import HORIZON, TEST_WEEKS, bias, bootstrap_wape_diff, origins, wape


def test_origins_cover_the_test_year():
    orgs = origins(156)
    targets = {t + h for t in orgs for h in range(1, HORIZON + 1)}
    assert min(targets) == 156 - TEST_WEEKS and max(targets) == 155
    assert len(targets) == TEST_WEEKS


def test_metrics():
    f, y = np.array([2.0, 0.0, 3.0]), np.array([1.0, 1.0, 2.0])
    assert wape(f, y) == 3 / 4
    assert bias(f, y) == 5 / 4 - 1
    df = pd.DataFrame({"a": [1.0, 1.0], "b": [0.0, 0.0], "demand": [1.0, 1.0], "shop_id": ["S1", "S2"]})
    point, lo, hi = bootstrap_wape_diff(df, "a", "b", n_boot=50)
    assert point == -1.0 and lo == hi == -1.0


def test_no_look_ahead(backtest_panel):
    """Scrambling everything after the first origin must not change forecasts made at that origin."""
    import copy

    t = origins(backtest_panel.n_weeks)[0]
    scrambled = copy.deepcopy(backtest_panel)
    rng = np.random.default_rng(0)
    future = scrambled.sales[t + 1 :]
    scrambled.sales[t + 1 :] = np.where(np.isnan(future), np.nan, rng.integers(0, 50, future.shape))
    for name, fn in BASELINES.items():
        a, b = fn(backtest_panel), fn(scrambled)
        np.testing.assert_array_equal(a[0], b[0], err_msg=name)


def test_baseline_findings(baseline_report):
    s = baseline_report["scores"]
    real = [m for m in s if m != "oracle"]
    assert all(s[m]["bias"] < -0.05 for m in real), "censored sales bias every baseline low"
    assert abs(s["oracle"]["bias"]) < 0.01
    assert all(s["oracle"]["wape"] <= s[m]["wape"] for m in real)
    assert all(s[m]["wape_scored_on_sales"] < s[m]["wape"] for m in ("naive", "moving_average_8", "croston_sba"))
    assert all(s[m]["area_wape"] < s[m]["wape"] for m in s)
    d = baseline_report["diff_ma_vs_croston"]
    assert d["lo"] > 0, "Croston's lower WAPE is not noise"


def test_doc_quotes_the_numbers(baseline_report):
    doc = (DOCS / "backtest.md").read_text()
    s = baseline_report["scores"]
    for text in [
        f"**{s['oracle']['wape']:.1%}**",
        f"| Croston (SBA) | {s['croston_sba']['wape']:.1%} | {s['croston_sba']['bias']:+.1%} |",
        f"{s['moving_average_8']['wape_scored_on_sales']:.1%} against sales",
    ]:
        assert text in doc, text

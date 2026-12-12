"""Model code never looks ahead; the stockout correction behaves; the model findings hold."""

import copy
import json

import numpy as np
import pytest
from scipy.stats import poisson

from analysis.common import DOCS, REPORTS
from forecast.core import origins
from forecast.features import FEATURES, censored_mean, context, corrected_history, make_features

MODELS_JSON = REPORTS / "models" / "models.json"


def test_censored_mean():
    mu = np.array([2.0, 2.0, 2.0, 50.0])
    c = np.array([0, 2, 6, 3])
    est = censored_mean(c, mu)
    assert est[0] == pytest.approx(2.0)  # no information: the mean
    assert (est >= c).all()
    assert est[1] < est[2]  # a higher floor means higher expected demand
    assert est[3] == pytest.approx(50.0, rel=1e-3)  # a floor far below the mean changes little
    d = np.arange(200)
    exact = (d * poisson.pmf(d, 2.0))[d >= 2].sum() / poisson.sf(1, 2.0)
    assert est[1] == pytest.approx(exact)


def _scramble_after(panel, t):
    p = copy.deepcopy(panel)
    rng = np.random.default_rng(1)
    fut = p.sales[t + 1 :]
    p.sales[t + 1 :] = np.where(np.isnan(fut), np.nan, rng.integers(0, 30, fut.shape))
    p.stockout[t + 1 :] = rng.random(p.stockout[t + 1 :].shape) < 0.5
    return p


def test_corrected_history(backtest_panel):
    p = backtest_panel
    corr = corrected_history(p)
    live = ~np.isnan(p.sales)
    assert (corr[live] >= p.sales[live]).all()
    assert (corr[live & ~p.stockout] == p.sales[live & ~p.stockout]).all()
    t = origins(p.n_weeks)[0]
    corr2 = corrected_history(_scramble_after(p, t))
    np.testing.assert_array_equal(corr[: t + 1], corr2[: t + 1])


def test_features_do_not_look_ahead(backtest_panel):
    p = backtest_panel
    ctx = context(p)
    t = origins(p.n_weeks)[0]
    q = _scramble_after(p, t)
    for h in (1, 4):
        a = make_features(p, ctx, p.sales, t, h)
        b = make_features(q, ctx, q.sales, t, h)
        assert list(a.columns[: len(FEATURES)]) == FEATURES
        np.testing.assert_array_equal(a[FEATURES].to_numpy(), b[FEATURES].to_numpy())


@pytest.fixture(scope="module")
def models_report():
    if not MODELS_JSON.exists():
        pytest.skip("run `make models` first")
    return json.loads(MODELS_JSON.read_text())


def test_model_findings(models_report):
    s = models_report["scores"]
    assert s["gbm_em"]["bias"] > s["gbm_raw"]["bias"] + 0.03, "censoring correction cuts the bias"
    assert s["gbm_drop"]["bias"] < s["gbm_raw"]["bias"], "dropping stockout weeks biases further"
    assert abs(s["gbm_true_demand"]["bias"]) < abs(s["gbm_em"]["bias"])
    for base in ("croston_sba", "moving_average_8"):
        assert s["gbm_em"]["wape"] < s[base]["wape"]
    assert models_report["diff_em_vs_croston"]["hi"] < 0, "beats Croston beyond noise"
    assert s["gbm_em"]["area_wape"] < s["gbm_raw"]["area_wape"]


def test_doc_quotes_the_numbers(models_report):
    doc = (DOCS / "models.md").read_text()
    s = models_report["scores"]
    for text in [
        f"**{s['gbm_em']['bias']:+.1%}**",
        f"{s['gbm_drop']['bias']:+.1%} against {s['gbm_raw']['bias']:+.1%}",
        f"| Boosting, stockouts treated as censored | {s['gbm_em']['wape']:.1%} | {s['gbm_em']['bias']:+.1%} |",
    ]:
        assert text in doc, text

"""Exploration findings hold, and the generated write-up quotes them correctly."""

from analysis.common import DOCS, REPORTS


def test_censoring_biases_a_sales_based_forecast(explore_report):
    ma = explore_report["moving_average"]
    assert ma["bias_from_sales"] < -0.08
    assert abs(ma["bias_from_demand"]) < 0.03
    c = explore_report["censoring"]
    assert c["lost_share_promo_weeks"] > 1.5 * c["lost_share_normal_weeks"]
    assert 0.3 < c["flagged_weeks_with_lost_demand"] < 0.8


def test_stockouts_shave_seasonal_peaks(explore_report):
    for country, x in explore_report["seasonal_lift"].items():
        assert x["sales_lift"] < x["demand_lift"], country


def test_intermittency_and_new_shops(explore_report):
    assert explore_report["intermittency"]["overall"]["intermittent"] > 0.4
    assert explore_report["volume"]["share_below_1_per_week"] > 0.25
    assert explore_report["new_shops"]["first_4_weeks_vs_mature"] < 0.5


def test_doc_quotes_the_numbers(explore_report):
    doc = (DOCS / "exploration.md").read_text()
    c, ma = explore_report["censoring"], explore_report["moving_average"]
    for text in [
        f"{c['lost_share']:.1%} of true demand was never recorded",
        f"**{-ma['bias_from_sales']:.1%}**",
        f"**{c['lost_share_promo_weeks']:.1%}**",
        f"**{c['flagged_weeks_with_lost_demand']:.0%}**",
        f"**{explore_report['intermittency']['overall']['intermittent']:.0%} intermittent**",
    ]:
        assert text in doc, text
    for chart in ("demand_vs_sales.png", "intermittency.png", "lost_demand.png"):
        assert (REPORTS / "explore" / chart).exists()

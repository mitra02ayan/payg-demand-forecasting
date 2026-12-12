"""Reorder-policy replay: findings hold and the write-up quotes them."""

import json

import pytest

from analysis.common import DOCS, REPORTS

DECISIONS_JSON = REPORTS / "decisions" / "decisions.json"


@pytest.fixture(scope="module")
def r():
    if not DECISIONS_JSON.exists():
        pytest.skip("run `make decisions` first")
    return json.loads(DECISIONS_JSON.read_text())


def test_replay_matches_history(r):
    assert 0.09 < r["today"]["lost_share"] < 0.14, "today's rule loses about what it lost in the simulated history"


def test_more_stock_loses_less(r):
    for key in ("current", "forecast_censored"):
        pts = sorted(r["sweeps"][key], key=lambda p: p["avg_stock_value"])
        lost = [p["lost_share"] for p in pts]
        assert all(a >= b for a, b in zip(lost, lost[1:], strict=False)), key


def test_forecast_rule_beats_current_rule(r):
    assert r["same_stock"]["forecast_lost_share"] < r["today"]["lost_share"] - 0.02
    assert r["same_fill"]["extra_stock_pct"] > 0.10
    assert r["cost_optimal"]["total_cost"] < r["best_current"]["total_cost"]


def test_calibration_carries_into_service(r):
    for tau, v in r["target_vs_achieved"].items():
        assert v["censored"] >= float(tau) - 0.005, tau
        assert v["sales"] < v["censored"], tau


def test_doc_quotes_the_numbers(r):
    doc = (DOCS / "decisions.md").read_text()
    for text in [
        f"**{r['today']['lost_share']:.1%}**",
        f"**{r['same_stock']['forecast_lost_share']:.1%}**",
        f"**{r['same_fill']['extra_stock_pct']:.0%} more stock**",
    ]:
        assert text in doc, text

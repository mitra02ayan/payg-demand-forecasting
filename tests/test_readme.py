"""Every headline number in the README matches the reports."""

import json

import pytest

from analysis.common import REPORTS, ROOT

README = (ROOT / "README.md").read_text()


def _load(name):
    path = REPORTS / name / f"{name}.json"
    if not path.exists():
        pytest.skip(f"run `make {name}` first")
    return json.loads(path.read_text())


def test_readme_numbers():
    ex, md, iv, dc = (_load(n) for n in ("explore", "models", "intervals", "decisions"))
    s = md["scores"]
    ev = iv["evaluation"]
    pct1 = lambda x: f"{x * 100:.1f}%"  # noqa: E731
    checks = [
        f"**{pct1(ex['censoring']['lost_share'])}**",
        f"**{pct1(ex['moving_average']['bias_from_sales'])}**",
        f"(the same average of true demand: {pct1(ex['moving_average']['bias_from_demand'])})",
        f"WAPE **{pct1(s['gbm_em']['wape'])}** against a noise floor of {pct1(s['oracle']['wape'])}",
        f"**{pct1(s['gbm_raw']['bias'])}** (trained on sales) → **{pct1(s['gbm_em']['bias'])}**",
        f"**{pct1(ev['nb_censored']['bias'])}** (calibrated distribution)",
        f"**{pct1(ev['nb_censored']['central80'])}**",
        f"**{pct1(dc['today']['lost_share'])}** with the current restocking rule",
        f"**{pct1(dc['same_stock']['forecast_lost_share'])}** with forecast-based reorder levels",
        f"**{dc['same_fill']['extra_stock_pct']:.0%}** more",
        f"bias worse ({pct1(s['gbm_drop']['bias'])})",
        f"about {ev['nb_sales']['upper90_exceeded'] / 0.1:.1f} times as often",
    ]
    for c in checks:
        assert c in README, f"README should contain {c!r}"

"""Distribution fitting recovers known parameters, handles censoring, and the interval findings hold."""

import json

import numpy as np
import pytest

from analysis.common import DOCS, REPORTS
from forecast.intervals import fit_nb, nb_params, pinball, quantiles

INTERVALS_JSON = REPORTS / "intervals" / "intervals.json"


def _nb_data(n=20000, m=1.1, k=2.5, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.3, 6, n)
    nn, p = nb_params(m * mu, k)
    return mu, rng.negative_binomial(nn, p)


def test_fit_recovers_parameters():
    mu, y = _nb_data()
    m, k = fit_nb(mu, y)
    assert m == pytest.approx(1.1, rel=0.03)
    assert k == pytest.approx(2.5, rel=0.15)


def test_censored_fit_undoes_stockouts():
    mu, d = _nb_data(seed=1)
    stock = np.ceil(1.3 * mu).astype(int)
    sales = np.minimum(d, stock)
    empty = sales == stock
    m_naive, k_naive = fit_nb(mu, sales)
    m_cens, k_cens = fit_nb(mu, sales, empty)
    assert m_naive < 1.0, "sales understate the level"
    assert k_naive > 4, "and the spread"
    assert m_cens == pytest.approx(1.1, rel=0.05)
    assert k_cens == pytest.approx(2.5, rel=0.25)


def test_quantiles_and_pinball():
    mu = np.array([0.5, 2.0, 8.0])
    q = quantiles(mu, [0.5, 0.9], k=2.0)
    assert (q[1] >= q[0]).all()
    assert (quantiles(mu, [0.9], k=2.0) >= quantiles(mu, [0.9])).all(), "neg. binomial is wider than Poisson"
    assert pinball(np.array([2.0]), np.array([2.0]), 0.9) == 0.0
    assert pinball(np.array([1.0]), np.array([2.0]), 0.9) == pytest.approx(0.9)


@pytest.fixture(scope="module")
def report():
    if not INTERVALS_JSON.exists():
        pytest.skip("run `make intervals` first")
    return json.loads(INTERVALS_JSON.read_text())


def test_interval_findings(report):
    ev = report["evaluation"]
    c = ev["nb_censored"]
    assert abs(c["central80"] - 0.80) < 0.02
    assert abs(c["upper90_exceeded"] - 0.10) < 0.015
    assert abs(c["bias"]) < abs(ev["poisson"]["bias"]), "the censored fit also corrects the level"
    assert ev["nb_sales"]["upper90_exceeded"] > 0.13
    assert ev["poisson"]["upper90_exceeded"] > 0.13
    assert c["pinball"] < min(ev["poisson"]["pinball"], ev["nb_sales"]["pinball"])
    assert 0.75 < report["area"]["central80"] < 0.88


def test_doc_quotes_the_numbers(report):
    doc = (DOCS / "intervals.md").read_text()
    c = report["evaluation"]["nb_censored"]
    for text in [f"**{c['central80']:.1%}**", f"**{c['upper90_exceeded']:.1%}**", f"**{c['bias']:+.1%}**",
                 f"**{report['area']['central80']:.1%}**"]:
        assert text in doc, text

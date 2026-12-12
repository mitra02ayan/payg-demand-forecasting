"""The dashboard runs end to end on the built data."""

import pytest

from analysis.common import REPORTS, ROOT


def test_app_runs():
    if not (REPORTS / "decisions" / "decisions.json").exists() or not (ROOT / "data" / "backtest").exists():
        pytest.skip("run `make all` first")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 3
    assert at.metric[0].value.endswith("%")

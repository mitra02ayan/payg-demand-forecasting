import pandas as pd
import pytest

from simulator.simulate import simulate


@pytest.fixture(scope="session")
def tables() -> dict[str, pd.DataFrame]:
    return simulate()


@pytest.fixture(scope="session")
def panel(tables) -> pd.DataFrame:
    keys = ["shop_id", "product_id", "week_start"]
    return tables["sales"].merge(tables["truth"], on=keys).sort_values(keys).reset_index(drop=True)


@pytest.fixture(scope="session")
def explore_report():
    """Run the exploration on the simulated data in data/raw (built by `make simulate`)."""
    import os

    from analysis.common import RAW

    if not (RAW / "sales.parquet").exists():
        if os.environ.get("REQUIRE_DATA"):
            pytest.fail("data/raw is missing: run `make simulate`")
        pytest.skip("data/raw is missing: run `make simulate`")
    from analysis.explore import run

    return run()


@pytest.fixture(scope="session")
def backtest_panel(explore_report):
    from forecast.core import build_panel

    return build_panel()


@pytest.fixture(scope="session")
def baseline_report(explore_report):
    from analysis.baselines import run

    return run()

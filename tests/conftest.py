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

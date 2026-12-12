"""Data tests: the simulated world is internally consistent and realistic."""

import numpy as np
import pandas as pd

from simulator.simulate import N_SHOPS, N_WEEKS, PRODUCTS, START, simulate, summary

KEYS = ["shop_id", "product_id", "week_start"]


def test_shape(tables, panel):
    shops = tables["shops"]
    assert len(shops) == N_SHOPS
    assert len(tables["products"]) == len(PRODUCTS)
    assert panel.groupby(["shop_id", "product_id"]).ngroups == N_SHOPS * len(PRODUCTS)
    weeks_open = ((START + pd.Timedelta(weeks=N_WEEKS) - shops["open_week_start"]).dt.days // 7).sum()
    assert len(panel) == weeks_open * len(PRODUCTS)
    assert not panel.duplicated(KEYS).any()


def test_hierarchy(tables):
    shops = tables["shops"]
    assert shops["country"].nunique() == 3
    assert shops["region"].nunique() == 9
    assert shops["area"].nunique() == 27
    # every area belongs to exactly one region and country
    assert (shops.groupby("area")[["region", "country"]].nunique() == 1).all().all()


def test_no_sales_before_opening(tables, panel):
    opened = panel.merge(tables["shops"][["shop_id", "open_week_start"]], on="shop_id")
    assert (opened["week_start"] >= opened["open_week_start"]).all()


def test_sales_are_demand_capped_by_stock(panel):
    assert (panel["sales_units"] == np.minimum(panel["true_demand"], panel["stock_start"])).all()
    assert (panel["stock_end"] == panel["stock_start"] - panel["sales_units"]).all()


def test_stockout_flag(panel):
    lost = panel["true_demand"] > panel["sales_units"]
    assert (panel["stockout"] == (panel["stock_end"] == 0)).all()
    assert not (lost & ~panel["stockout"]).any(), "demand can only be lost when the shelf is empty"
    # the flag is observable but imperfect: some empty-shelf weeks lost nothing
    assert 0.3 < lost[panel["stockout"]].mean() < 0.8


def test_stock_flows_week_to_week(panel):
    prev_end = panel.groupby(["shop_id", "product_id"])["stock_end"].shift().fillna(0)
    assert (panel["stock_start"] == prev_end + panel["delivered"]).all()


def test_realistic_levels(tables):
    info = summary(tables)
    assert 0.05 < info["lost_demand_share"] < 0.20
    p = info["by_product"]
    assert p["P1"]["zero_weeks"] < 0.2, "lanterns sell most weeks"
    assert p["P4"]["zero_weeks"] > 0.5, "TVs are intermittent"


def test_promotions_raise_demand_and_stockouts(tables, panel):
    promos = tables["promotions"].assign(promo=True)
    d = panel.merge(tables["shops"][["shop_id", "area"]], on="shop_id").merge(
        promos, on=["area", "product_id", "week_start"], how="left"
    )
    d["promo"] = d["promo"].fillna(False).astype(bool)
    g = d.groupby("promo")[["true_demand", "sales_units"]].sum()
    lost = 1 - g["sales_units"] / g["true_demand"]
    assert lost[True] > 1.5 * lost[False], "the current rule ignores promotions"


def test_price_change_lifts_demand(panel):
    p3 = panel[panel["product_id"] == "P3"]
    week = (p3["week_start"] - START).dt.days // 7
    before = p3[week.between(60, 77)]
    after = p3[week.between(78, 95)]
    assert after["expected_demand"].mean() > 1.1 * before["expected_demand"].mean()


def test_reproducible():
    a, b = simulate(), simulate()
    pd.testing.assert_frame_equal(a["sales"], b["sales"])
    pd.testing.assert_frame_equal(a["truth"], b["truth"])

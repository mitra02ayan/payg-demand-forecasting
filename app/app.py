"""Streamlit dashboard: forecasts, intervals and reorder levels for the simulated shops.

Run `make all` first, then: streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
BACKTEST = ROOT / "data" / "backtest" / "gbm_em.parquet"
REPORTS = ROOT / "reports"
BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"

st.set_page_config(page_title="PAYG demand forecasting", layout="wide")


@st.cache_data
def load():
    needed = [RAW / "sales.parquet", BACKTEST, REPORTS / "intervals" / "intervals.json",
              REPORTS / "decisions" / "decisions.json"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        return None, missing
    keys = ["shop_id", "product_id", "week_start"]
    panel = pd.read_parquet(RAW / "sales.parquet").merge(pd.read_parquet(RAW / "truth.parquet"), on=keys)
    shops = pd.read_parquet(RAW / "shops.parquet")
    prods = pd.read_parquet(RAW / "products.parquet")
    weeks = pd.DatetimeIndex(sorted(panel["week_start"].unique()))
    fc = pd.read_parquet(BACKTEST)
    fc["week_start"] = weeks[fc["week"].to_numpy()]
    reports = {name: json.loads((REPORTS / name / f"{name}.json").read_text())
               for name in ("models", "intervals", "decisions")}
    return {"panel": panel, "shops": shops, "products": prods, "fc": fc, "weeks": weeks, "reports": reports}, []


def quantile(mu, tau, m, k):
    mean = np.maximum(m * np.asarray(mu, dtype=float), 1e-6)
    return nbinom.ppf(tau, k, k / (k + mean))


data, missing = load()
st.title("Shop demand forecasting and reorder levels")
st.caption("Fictional pay-as-you-go solar retailer, 200 shops, 6 products, 3 years of weekly data. "
           "All data is synthetic; the simulator keeps true demand, so every number is checked against it.")
if data is None:
    st.error("Data not found: " + ", ".join(missing) + ". Run `make all` first.")
    st.stop()

R = data["reports"]
params = R["intervals"]["params"]["nb_censored"]
names = data["products"].set_index("product_id")["name"].to_dict()
tab1, tab2, tab3 = st.tabs(["Summary", "Forecast explorer", "Reorder levels"])

with tab1:
    d, m, iv = R["decisions"], R["models"]["scores"], R["intervals"]["evaluation"]["nb_censored"]
    c = st.columns(4)
    c[0].metric("Demand lost today", f"{d['today']['lost_share']:.1%}", help="Current restocking rule, test year")
    c[1].metric("Lost with forecast reorder levels", f"{d['same_stock']['forecast_lost_share']:.1%}",
                delta=f"{(d['same_stock']['forecast_lost_share'] - d['today']['lost_share']) * 100:+.1f} pts",
                delta_color="inverse", help="Same average stock on the shelves as today")
    c[2].metric("Forecast bias after calibration", f"{iv['bias']:+.1%}",
                help="Censored boosting mean with the censored negative binomial fit")
    c[3].metric("Weeks inside the 80% interval", f"{iv['central80']:.1%}")
    st.subheader("Model scoreboard (last 52 weeks, against true demand)")
    from analysis.models import LABELS

    board = pd.DataFrame(m).T[["wape", "bias", "area_wape"]].sort_values("wape")
    board.index = [LABELS.get(i, i) for i in board.index]
    board.columns = ["WAPE", "Bias", "WAPE, area level"]
    board = board.round(3).replace(-0.0, 0.0)
    st.dataframe(board.style.format("{:.1%}"), width="stretch")
    left, right = st.columns(2)
    left.image(str(REPORTS / "models" / "accuracy_vs_bias.png"))
    right.image(str(REPORTS / "decisions" / "frontier.png"))

with tab2:
    shops = data["shops"]
    c1, c2, c3 = st.columns(3)
    country = c1.selectbox("Country", sorted(shops["country"].unique()))
    shop = c2.selectbox("Shop", sorted(shops.loc[shops["country"] == country, "shop_id"]))
    pid = c3.selectbox("Product", list(names), format_func=lambda p: names[p])
    hist = data["panel"].query("shop_id == @shop and product_id == @pid").sort_values("week_start")
    f = data["fc"].query("shop_id == @shop and product_id == @pid").sort_values("week_start")
    pr = params[pid]
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=120)
    ax.plot(hist["week_start"], hist["true_demand"], color=ORANGE, linewidth=1.2, label="True demand")
    ax.plot(hist["week_start"], hist["sales_units"], color=INK, linewidth=1.2, alpha=0.6, label="Recorded sales")
    so = hist[hist["stockout"]]
    ax.scatter(so["week_start"], so["sales_units"], color=INK, s=8, label="Week ended in a stockout")
    if len(f):
        lo = quantile(f["gbm_em"], 0.1, pr["m"], pr["k"])
        hi = quantile(f["gbm_em"], 0.9, pr["m"], pr["k"])
        ax.fill_between(f["week_start"], lo, hi, step="mid", color=BLUE, alpha=0.18, label="80% interval")
        ax.plot(f["week_start"], pr["m"] * f["gbm_em"], color=BLUE, linewidth=2, label="Forecast (mean)")
    ax.set_ylim(0, None)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=5, loc="upper left")
    st.pyplot(fig)
    lost = (hist["true_demand"] - hist["sales_units"]).sum()
    st.caption(f"{names[pid]} at {shop}: {lost:,.0f} units of demand lost to stockouts over three years "
               f"({lost / max(hist['true_demand'].sum(), 1):.0%}). Forecasts shown for the test year, made up to "
               "4 weeks ahead.")

with tab3:
    st.markdown("Order up to the **service level** quantile of next week's forecast. Higher service holds more "
                "stock and loses fewer sales.")
    tau = st.slider("Service level (chance next week's demand fits on the shelf)", 0.5, 0.99, 0.9, 0.01)
    areas = sorted(data["shops"]["area"].unique())
    area = st.selectbox("Area", areas)
    last_week = int(data["fc"]["week"].max())
    f = data["fc"][data["fc"]["week"] == last_week].merge(data["shops"][["shop_id", "area"]], on="shop_id")
    f = f[f["area"] == area].copy()
    f["m"] = f["product_id"].map(lambda p: params[p]["m"])
    f["k"] = f["product_id"].map(lambda p: params[p]["k"])
    f["forecast"] = f["m"] * f["gbm_em"]
    f["reorder_level"] = quantile(f["gbm_em"], tau, f["m"].to_numpy(), f["k"].to_numpy()).astype(int)
    table = f.pivot(index="shop_id", columns="product_id", values="reorder_level").rename(columns=names)
    st.subheader(f"Units to hold for the week of {data['weeks'][last_week].date()} in {area}")
    st.dataframe(table, width="stretch")
    cost = data["products"].set_index("product_id")["unit_cost"]
    value = (f["reorder_level"] * f["product_id"].map(cost)).sum()
    st.caption(f"Stock value at these levels: {value:,.0f}. Cost-optimal service levels for these products are "
               f"{R['decisions']['cost_optimal']['tau_range']} (margin lost vs holding cost).")

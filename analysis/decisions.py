"""From forecasts to reorder levels: replay the test year with different restocking policies.

Each policy sets, every week, how many units each shop should hold for each product next week. The
replay uses the simulator's true demand, so lost sales and stock on the shelf are known exactly. All
policies face the same demand and the same warehouse shortfalls.

Policies:
- current rule: order up to `cover` x the last 4 weeks' average sales (today's rule uses 1.7)
- forecast rule: order up to the tau-quantile of next week's demand forecast (censored boosting mean,
  negative binomial spread from step 6)

Needs `make models` and `make intervals` first.
Writes reports/decisions/ (decisions.json, chart) and docs/decisions.md.
Usage: python -m analysis.decisions
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import nbinom  # noqa: E402

from analysis.common import DOCS, REPORTS, ROOT, products  # noqa: E402
from forecast.core import build_panel  # noqa: E402

OUT = REPORTS / "decisions"
BACKTEST = ROOT / "data" / "backtest" / "gbm_em.parquet"
INTERVALS = REPORTS / "intervals" / "intervals.json"
TEST_START = 104
SUPPLY_SHORT_PROB = 0.06  # same warehouse shortfall rate as in the simulated history
CURRENT_COVER = 1.7
COVERS = [1.4, 1.7, 2.0, 2.4, 2.8, 3.3, 4.0, 5.0]
TAUS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
BLUE, ORANGE, YELLOW, INK, MUTED, GRID = "#257de0", "#f47230", "#f2a600", "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------------------------------------
# Replay
# ------------------------------------------------------------------------------------------------
class World:
    """Test-year demand and starting stock for series open before the test year."""

    def __init__(self):
        panel = build_panel()
        open_week = ((panel.series["open_week_start"] - panel.weeks[0]).dt.days // 7).to_numpy()
        self.cols = np.flatnonzero(open_week < TEST_START)
        self.n_new = int((open_week >= TEST_START).sum())
        self.weeks = panel.n_weeks
        self.demand = panel.demand[TEST_START:, self.cols].astype(int)
        self.sales_hist = panel.sales[TEST_START - 4 : TEST_START, self.cols]
        start = pd.read_parquet(ROOT / "data" / "raw" / "sales.parquet", columns=["shop_id", "product_id",
                                                                                   "week_start", "stock_start"])
        s0 = start[start["week_start"] == panel.weeks[TEST_START]].set_index(["shop_id", "product_id"])
        key = panel.series.iloc[self.cols][["shop_id", "product_id"]]
        self.stock0 = s0.loc[list(key.itertuples(index=False, name=None)), "stock_start"].to_numpy().astype(int)
        prod = products().set_index("product_id")
        pid = panel.series["product_id"].to_numpy()[self.cols]
        self.pid = pid
        self.margin = prod.loc[pid, "margin"].to_numpy()
        self.unit_cost = prod.loc[pid, "unit_cost"].to_numpy()
        self.holding = prod.loc[pid, "holding_cost_week"].to_numpy()
        min_stock = {"P1": 2}
        self.min_stock = np.array([min_stock.get(p, 1) for p in pid])
        rng = np.random.default_rng(2027)
        self.short = rng.random(self.demand.shape) < SUPPLY_SHORT_PROB
        # forecast mean for each test week from the most recent forecast date
        fc = pd.read_parquet(BACKTEST, columns=["series", "week", "gbm_em"])
        pos = pd.Series(np.arange(len(self.cols)), index=self.cols)
        fc = fc[fc["series"].isin(self.cols)]
        self.mu = np.full(self.demand.shape, np.nan)
        self.mu[fc["week"].to_numpy() - TEST_START, pos.loc[fc["series"]].to_numpy()] = fc["gbm_em"].to_numpy()

    def replay(self, target_fn) -> dict:
        """target_fn(w, sales_history) -> order-up-to level for week w+1 (array over series)."""
        W, S = self.demand.shape
        stock = self.stock0.copy()
        hist = [row for row in self.sales_hist]
        lost = sold = 0
        inv_value = inv_units = holding = lost_margin = 0.0
        stockout_weeks = 0
        for w in range(W):
            d = self.demand[w]
            s = np.minimum(d, stock)
            end = stock - s
            sold += s.sum()
            lost += (d - s).sum()
            lost_margin += ((d - s) * self.margin).sum()
            holding += (end * self.holding).sum()
            inv_units += end.sum()
            inv_value += (end * self.unit_cost).sum()
            stockout_weeks += (d > s).sum()
            hist.append(s)
            if w + 1 < W:
                target = target_fn(w + 1, hist)
                order = np.maximum(0, target - end)
                order = np.where(self.short[w], order // 2, order)
                stock = end + order
        total = self.demand.sum()
        return {
            "fill_rate": float(sold / total),
            "lost_share": float(lost / total),
            "weeks_with_lost_sales": float(stockout_weeks / (W * S)),
            "avg_stock_value": float(inv_value / W),
            "avg_stock_units": float(inv_units / W),
            "lost_margin": float(lost_margin),
            "holding_cost": float(holding),
            "total_cost": float(lost_margin + holding),
        }

    def current_rule(self, cover: float):
        def target(w, hist):
            recent = np.asarray(hist[-4:], dtype=float)
            n = (~np.isnan(recent)).sum(0)
            avg = np.where(n > 0, np.nansum(recent, axis=0) / np.maximum(n, 1), 0.0)
            return np.maximum(self.min_stock, np.ceil(cover * avg + 0.5)).astype(int)

        return target

    def forecast_rule(self, params: dict, tau: float | np.ndarray):
        m = np.array([params[p]["m"] for p in self.pid])
        k = np.array([params[p]["k"] for p in self.pid])
        taus = np.broadcast_to(np.asarray(tau, dtype=float), (len(self.pid),))

        def target(w, hist):
            mean = np.maximum(m * np.nan_to_num(self.mu[w]), 1e-6)
            q = nbinom.ppf(taus, k, k / (k + mean))
            return np.maximum(q, 0).astype(int)

        return target


def interpolate(xs: list[float], ys: list[float], x: float) -> float:
    order = np.argsort(xs)
    return float(np.interp(x, np.asarray(xs)[order], np.asarray(ys)[order]))


# ------------------------------------------------------------------------------------------------
def chart(r: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
    series = [
        ("current", "Current rule (cover x 4-week average sales)", ORANGE, "cover", "{:.1f}x"),
        ("forecast_sales", "Forecast, spread fitted on sales", YELLOW, "tau", "{:.0%}"),
        ("forecast_censored", "Forecast, stockouts censored", BLUE, "tau", "{:.0%}"),
    ]
    for key, label, color, pkey, fmt in series:
        pts = r["sweeps"][key]
        x = [p["avg_stock_value"] / 1e6 for p in pts]
        y = [p["lost_share"] for p in pts]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=4, label=label)
        if key != "forecast_sales":
            below = key == "forecast_censored"
            for p, xi, yi in zip(pts, x, y, strict=True):
                if p[pkey] in (2.4, 3.3, 5.0, 0.5, 0.7, 0.9, 0.98):
                    offset = (-5, -11) if below else (4, 5)
                    if below and p[pkey] == 0.98:
                        offset = (6, -10)
                    ax.annotate(fmt.format(p[pkey]), (xi, yi), xytext=offset, textcoords="offset points",
                                fontsize=7, color=MUTED, ha="right" if offset[0] < 0 else "left")
    o = r["cost_optimal"]
    ax.scatter([o["avg_stock_value"] / 1e6], [o["lost_share"]], s=70, marker="*", color=BLUE, zorder=4)
    ax.annotate("cost-optimal levels", (o["avg_stock_value"] / 1e6, o["lost_share"]), xytext=(20, 45),
                textcoords="offset points", fontsize=7.5, color=INK, ha="left",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    cur = r["today"]
    ax.scatter([cur["avg_stock_value"] / 1e6], [cur["lost_share"]], s=90, facecolor="none", edgecolor=INK,
               linewidth=1.4, zorder=4)
    ax.annotate("today (1.7x)", (cur["avg_stock_value"] / 1e6, cur["lost_share"]), xytext=(9, 7),
                textcoords="offset points", fontsize=8, color=INK, ha="left")
    ax.set_xlabel("Average stock on shelves (value, millions)", fontsize=8.5, color=MUTED)
    ax.set_ylabel("Share of demand lost to stockouts", fontsize=8.5, color=MUTED)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, None)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Test-year replay: for the same stock on the shelf, forecast-based reorder levels lose fewer sales",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "frontier.png")
    plt.close(fig)


def write_doc(r: dict) -> None:
    t, same_stock, same_fill, opt = r["today"], r["same_stock"], r["same_fill"], r["cost_optimal"]
    cal = r["target_vs_achieved"]
    gaps = [100 * (v["censored"] - v["sales"]) for v in cal.values()]
    gap_lo, gap_hi = min(gaps), max(gaps)
    best = r["best_current"]
    cal_rows = "\n".join(
        f"| {float(k):.0%} | {v['censored']:.1%} | {v['sales']:.1%} |" for k, v in cal.items()
    )
    doc = f"""# From forecasts to reorder levels

*Generated by `analysis/decisions.py`. Do not edit by hand.*

## Setup

The test year is replayed week by week for the {r['n_series']:,} shop × product series open before it, under
different restocking policies. Each week a policy sets how many units each shop should hold next week; the order
arrives the following week, and {SUPPLY_SHORT_PROB:.0%} of deliveries arrive half-filled, as in the history. Demand
is the simulator's **true demand**, identical for every policy, so lost sales and stock on the shelf are exact.

- **Current rule:** order up to `cover` × the last 4 weeks' average sales. Today the cover is {CURRENT_COVER}.
- **Forecast rule:** order up to the **τ-quantile** of next week's demand: the censored boosting model's mean
  (step 5) with the negative binomial spread fitted with stockouts censored (step 6).

Costs per unit: a lost sale costs the product's margin; a unit left on the shelf at week end costs about 0.4% of its
value a week (capital, damage, ageing).

## Results

![Frontier](../reports/decisions/frontier.png)

**Today:** the current rule loses **{t['lost_share']:.1%}** of demand while holding {t['avg_stock_value'] / 1e6:.2f}M
of stock on average.

1. **Same stock, fewer lost sales.** Holding the same average stock value, forecast-based reorder levels lose
   **{same_stock['forecast_lost_share']:.1%}** of demand instead of {t['lost_share']:.1%}
   ({same_stock['lost_units_saved']:,.0f} more units sold in the year, worth
   {same_stock['margin_saved'] / 1e6:.2f}M in margin). The stock is the same; it sits where demand will be.
2. **Same service, less stock.** To lose as little as the forecast rule does at today's stock level, the current rule
   would need **{same_fill['extra_stock_pct']:.0%} more stock** on the shelves.
3. **Cost-optimal levels.** Setting τ per product from the costs (margin lost vs holding cost, the newsvendor ratio,
   {opt['tau_range']}) gives a total cost of **{opt['total_cost'] / 1e6:.2f}M** against {t['total_cost'] / 1e6:.2f}M
   for today's rule ({opt['saving_pct']:.0%} lower): lost sales {opt['lost_share']:.1%}, with
   {opt['avg_stock_value'] / 1e6:.2f}M of stock on average. Margins are large relative to holding costs, so the
   optimum is to hold more, not less; that depends on the holding cost, which a real business should estimate
   carefully (capital, theft, damage and ageing). Even the best cover for the current rule ({best['cover']:.1f}×, the
   cheapest in the sweep) costs {best['total_cost'] / 1e6:.2f}M, {best['total_cost'] / opt['total_cost'] - 1:.0%} more
   than the forecast rule.
4. **Calibration matters for the decision.** Asking for a τ service level, how often did the week's demand fit on
   the shelf? With stockouts censored, every target is met. With the spread fitted on sales, service is
   {gap_lo:.0f}–{gap_hi:.0f} points lower at every level, and the 90% and 95% targets are missed:

| Target (τ) | Weeks with no lost sale: censored fit | Spread fitted on sales |
|---|---|---|
{cal_rows}

*Achieved levels sit a little above τ because stock comes in whole units and leftovers carry over, and slip below
it when a delivery arrives half-filled.*

## Limits

- Shops that opened during the test year ({r['n_new_series']} series) are left out; they need a cold-start rule.
- Forecasts come from a forecast date up to 4 weeks earlier; a weekly refresh would do a little better.
- Costs are invented; the comparison at equal stock (finding 1) does not depend on them.
"""
    (DOCS / "decisions.md").write_text(doc)


def run(verbose: bool = True) -> dict:
    for path in (BACKTEST, INTERVALS):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `make models` and `make intervals` first")
    OUT.mkdir(parents=True, exist_ok=True)
    world = World()
    params = json.loads(INTERVALS.read_text())["params"]

    sweeps = {"current": [], "forecast_censored": [], "forecast_sales": []}
    for c in COVERS:
        sweeps["current"].append({"cover": c, **world.replay(world.current_rule(c))})
    for tau in TAUS:
        sweeps["forecast_censored"].append({"tau": tau, **world.replay(world.forecast_rule(params["nb_censored"],
                                                                                            tau))})
        sweeps["forecast_sales"].append({"tau": tau, **world.replay(world.forecast_rule(params["nb_sales"], tau))})
    today = next(p for p in sweeps["current"] if p["cover"] == CURRENT_COVER)

    fc, cur = sweeps["forecast_censored"], sweeps["current"]
    lost_at_same_stock = interpolate([p["avg_stock_value"] for p in fc], [p["lost_share"] for p in fc],
                                     today["avg_stock_value"])
    total_demand = int(world.demand.sum())
    saved_units = (today["lost_share"] - lost_at_same_stock) * total_demand
    avg_margin = float((world.demand * world.margin).sum() / total_demand)
    # stock the current rule needs to match that lost share
    stock_needed = interpolate([p["lost_share"] for p in cur], [p["avg_stock_value"] for p in cur],
                               lost_at_same_stock)

    # cost-optimal tau per product: newsvendor critical ratio
    prod = products().set_index("product_id")
    ratio = (prod["margin"] / (prod["margin"] + prod["holding_cost_week"])).to_dict()
    tau_vec = np.array([ratio[p] for p in world.pid])
    opt = world.replay(world.forecast_rule(params["nb_censored"], tau_vec))

    def achieved(params_key: str) -> dict:
        out = {}
        for tau in (0.7, 0.8, 0.9, 0.95):
            res = world.replay(world.forecast_rule(params[params_key], tau))
            out[str(tau)] = 1 - res["weeks_with_lost_sales"]
        return out

    a_c, a_s = achieved("nb_censored"), achieved("nb_sales")
    r = {
        "n_series": int(len(world.cols)),
        "n_new_series": world.n_new,
        "sweeps": sweeps,
        "today": today,
        "same_stock": {
            "forecast_lost_share": lost_at_same_stock,
            "lost_units_saved": float(saved_units),
            "margin_saved": float(saved_units * avg_margin),
        },
        "same_fill": {"stock_needed": stock_needed,
                      "extra_stock_pct": float(stock_needed / today["avg_stock_value"] - 1)},
        "cost_optimal": {
            **opt,
            "tau_range": f"{min(ratio.values()):.3f} to {max(ratio.values()):.3f}",
            "saving_pct": float(1 - opt["total_cost"] / today["total_cost"]),
        },
        "target_vs_achieved": {k: {"censored": a_c[k], "sales": a_s[k]} for k in a_c},
        "best_current": min(cur, key=lambda p: p["total_cost"]),
    }
    (OUT / "decisions.json").write_text(json.dumps(r, indent=2))
    chart(r)
    write_doc(r)
    return r


def main() -> None:
    r = run()
    t = r["today"]
    print(f"today (cover {CURRENT_COVER}): lost {t['lost_share']:.1%}, stock {t['avg_stock_value'] / 1e6:.2f}M, "
          f"cost {t['total_cost'] / 1e6:.2f}M")
    s = r["same_stock"]
    print(f"forecast rule at the same stock: lost {s['forecast_lost_share']:.1%} "
          f"(+{s['lost_units_saved']:,.0f} units, +{s['margin_saved'] / 1e6:.2f}M margin)")
    print(f"current rule needs {r['same_fill']['extra_stock_pct']:+.0%} stock to match")
    o = r["cost_optimal"]
    print(f"cost-optimal tau ({o['tau_range']}): lost {o['lost_share']:.1%}, stock {o['avg_stock_value'] / 1e6:.2f}M, "
          f"cost {o['total_cost'] / 1e6:.2f}M ({o['saving_pct']:.0%} lower)")
    print("target vs achieved:", {k: f"{v['censored']:.1%} vs {v['sales']:.1%}"
                                  for k, v in r["target_vs_achieved"].items()})
    print("wrote reports/decisions/ and docs/decisions.md")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()

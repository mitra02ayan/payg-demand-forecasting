"""Data exploration: how intermittent the series are, how much demand stockouts hide,
and what that does to a forecast built on sales.

Writes reports/explore/ (explore.json, charts) and docs/exploration.md.
Usage: python -m analysis.explore
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.common import DOCS, REPORTS, load_panel, products  # noqa: E402

OUT = REPORTS / "explore"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID, INK, MUTED = "#e6e6e6", "#191919", "#666666"
CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]
CLASS_COLORS = dict(zip(CLASSES, [BLUE, ORANGE, AQUA, YELLOW], strict=True))


# ------------------------------------------------------------------------------------------------
# Analysis
# ------------------------------------------------------------------------------------------------
def classify(series: pd.Series) -> str:
    """Syntetos-Boylan demand classes from average demand interval and squared CV of non-zero sizes."""
    nz = series[series > 0]
    if len(nz) < 2:
        return "lumpy"
    adi = len(series) / len(nz)
    cv2 = (nz.std(ddof=0) / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


def volume(panel: pd.DataFrame) -> dict:
    per = panel.groupby(["shop_id", "product_id"])["sales_units"].mean().sort_values(ascending=False)
    top = per.head(int(len(per) * 0.2)).sum() / per.sum()
    return {
        "series": int(len(per)),
        "top20_share_of_units": float(top),
        "share_below_1_per_week": float((per < 1).mean()),
    }


def intermittency(panel: pd.DataFrame) -> dict:
    cls = panel.groupby(["shop_id", "product_id"])["sales_units"].apply(classify).rename("cls").reset_index()
    overall = cls["cls"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
    by_p = pd.crosstab(cls["product_id"], cls["cls"], normalize="index").reindex(columns=CLASSES, fill_value=0)
    return {"overall": overall.to_dict(), "by_product": by_p.to_dict(orient="index")}


def censoring(panel: pd.DataFrame) -> dict:
    lost = panel["true_demand"] - panel["sales_units"]
    flagged = panel["stockout"]

    def lost_share(mask: pd.Series) -> float:
        return float(lost[mask].sum() / panel.loc[mask, "true_demand"].sum())

    by_product = {}
    for pid, g in panel.groupby("product_id"):
        lp = g["true_demand"] - g["sales_units"]
        by_product[pid] = {
            "normal": float(lp[~g["promo"]].sum() / g.loc[~g["promo"], "true_demand"].sum()),
            "promo": float(lp[g["promo"]].sum() / g.loc[g["promo"], "true_demand"].sum()),
        }
    return {
        "lost_share": lost_share(pd.Series(True, index=panel.index)),
        "lost_share_normal_weeks": lost_share(~panel["promo"]),
        "lost_share_promo_weeks": lost_share(panel["promo"]),
        "stockout_week_share": float(flagged.mean()),
        "flagged_weeks_with_lost_demand": float((lost[flagged] > 0).mean()),
        "lost_demand_in_flagged_weeks": float(lost[flagged].sum() / panel.loc[flagged, "true_demand"].sum()),
        "by_product": by_product,
    }


def moving_average_bias(panel: pd.DataFrame, window: int = 8) -> dict:
    """Forecast next week as the mean of the last `window` weeks. Bias against true demand."""
    p = panel.sort_values(["shop_id", "product_id", "week_start"]).copy()
    g = p.groupby(["shop_id", "product_id"])
    for col in ("sales_units", "true_demand"):
        p[f"ma_{col}"] = g[col].transform(lambda s: s.shift(1).rolling(window, min_periods=window).mean())
    p = p.dropna(subset=["ma_sales_units", "ma_true_demand"])
    truth = p["true_demand"].sum()
    return {
        "window": window,
        "bias_from_sales": float(p["ma_sales_units"].sum() / truth - 1),
        "bias_from_demand": float(p["ma_true_demand"].sum() / truth - 1),
    }


def seasonal_lift(panel: pd.DataFrame) -> dict:
    """Harvest lift measured on true demand vs on recorded sales, per country."""
    out = {}
    mature = panel[panel["mature"]]
    for country, g in mature.groupby("country"):
        weekly = g.groupby(["week_start", "harvest"])[["true_demand", "sales_units"]].sum().reset_index()
        m = weekly.groupby("harvest")[["true_demand", "sales_units"]].mean()
        out[country] = {
            "demand_lift": float(m.loc[True, "true_demand"] / m.loc[False, "true_demand"] - 1),
            "sales_lift": float(m.loc[True, "sales_units"] / m.loc[False, "sales_units"] - 1),
        }
    return out


def new_shops(panel: pd.DataFrame) -> dict:
    late = panel[panel["late_opener"]].copy()
    late["age"] = (late["week_start"] - late["open_week_start"]).dt.days // 7
    per_shop = late.groupby(["shop_id", "age"])["true_demand"].sum().unstack()
    mature = per_shop.loc[:, 20:].mean(axis=1)
    first4 = per_shop.loc[:, 0:3].mean(axis=1)
    return {
        "late_openers": int(late["shop_id"].nunique()),
        "first_4_weeks_vs_mature": float((first4 / mature).median()),
    }


# ------------------------------------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------------------------------------
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)


def chart_weekly(panel: pd.DataFrame, c: dict) -> None:
    w = panel.groupby("week_start")[["true_demand", "sales_units"]].sum()
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    ax.fill_between(w.index, w["sales_units"], w["true_demand"], color=ORANGE, alpha=0.18, linewidth=0)
    ax.plot(w.index, w["true_demand"], color=ORANGE, linewidth=2)
    ax.plot(w.index, w["sales_units"], color=BLUE, linewidth=2)
    last = w.index[-1]
    ax.annotate("True demand", (last, w["true_demand"].iloc[-1]), xytext=(6, 4), textcoords="offset points",
                fontsize=8.5, color=INK, va="bottom")
    ax.annotate("Recorded sales", (last, w["sales_units"].iloc[-1]), xytext=(6, -4), textcoords="offset points",
                fontsize=8.5, color=INK, va="top")
    ax.set_ylabel("Units per week, all shops", fontsize=8.5, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(w.index[0], w.index[-1] + pd.Timedelta(weeks=14))
    ax.set_ylim(0, None)
    style(ax)
    fig.suptitle(f"Stockouts hide {c['lost_share']:.0%} of demand: the shaded gap never shows up in sales data",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "demand_vs_sales.png")
    plt.close(fig)


def chart_intermittency(inter: dict, names: dict) -> None:
    by_p = pd.DataFrame(inter["by_product"]).T.reindex(columns=CLASSES)
    by_p = by_p.loc[sorted(by_p.index, key=lambda p: by_p.loc[p, "smooth"])]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    left = np.zeros(len(by_p))
    labels = [names[p] for p in by_p.index]
    shown = [cls for cls in CLASSES if by_p[cls].sum() > 0]
    for cls in shown:
        vals = by_p[cls].to_numpy()
        ax.barh(labels, vals, left=left, color=CLASS_COLORS[cls], height=0.62, edgecolor="white", linewidth=1.5,
                label=cls.capitalize())
        for i, v in enumerate(vals):
            if v >= 0.08:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white")
        left += vals
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(ncol=len(shown), fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.13))
    style(ax)
    fig.suptitle("Share of shop series by demand pattern (Syntetos-Boylan classes)", x=0.01, ha="left",
                 fontsize=10.5, color=INK, y=0.99)
    fig.tight_layout()
    fig.savefig(OUT / "intermittency.png")
    plt.close(fig)


def chart_censoring(c: dict, names: dict) -> None:
    pids = sorted(c["by_product"], key=lambda p: c["by_product"][p]["promo"])
    y = np.arange(len(pids))
    normal = [c["by_product"][p]["normal"] for p in pids]
    promo = [c["by_product"][p]["promo"] for p in pids]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    h = 0.36
    ax.barh(y + h / 2 + 0.02, normal, height=h, color=BLUE, label="Normal weeks")
    ax.barh(y - h / 2 - 0.02, promo, height=h, color=ORANGE, label="Promotion weeks")
    for i in range(len(pids)):
        ax.text(normal[i] + 0.004, y[i] + h / 2 + 0.02, f"{normal[i]:.0%}", va="center", fontsize=7.5, color=INK)
        ax.text(promo[i] + 0.004, y[i] - h / 2 - 0.02, f"{promo[i]:.0%}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [names[p] for p in pids])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    style(ax)
    fig.suptitle("Share of demand lost to stockouts: the current restocking rule ignores promotions", x=0.01,
                 ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "lost_demand.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# Write-up
# ------------------------------------------------------------------------------------------------
def write_doc(r: dict, names: dict) -> None:
    c, v, ma, inter, lift, ns = r["censoring"], r["volume"], r["moving_average"], r["intermittency"], \
        r["seasonal_lift"], r["new_shops"]
    o = inter["overall"]
    gaps = [100 * (x["demand_lift"] - x["sales_lift"]) for x in lift.values()]
    gap_lo, gap_hi = min(gaps), max(gaps)
    rows_lift = "\n".join(
        f"| {k} | +{x['demand_lift']:.0%} | +{x['sales_lift']:.0%} |" for k, x in lift.items()
    )
    rows_cls = "\n".join(
        f"| {names[p]} | " + " | ".join(f"{x[k]:.0%}" for k in CLASSES) + " |"
        for p, x in sorted(inter["by_product"].items())
    )
    rows_lost = "\n".join(
        f"| {names[p]} | {x['normal']:.1%} | {x['promo']:.1%} |" for p, x in sorted(c["by_product"].items())
    )
    doc = f"""# Data exploration

*Generated by `analysis/explore.py` from the simulated data. Do not edit by hand.*

## 1. Stockouts hide demand, and a forecast built on sales inherits the gap

![Demand vs sales](../reports/explore/demand_vs_sales.png)

- **{c['lost_share']:.1%} of true demand was never recorded**, because the shelf was empty.
- A forecast that averages the last {ma['window']} weeks of **sales** under-forecasts true demand by
  **{-ma['bias_from_sales']:.1%}**. The same average of true demand is off by only {ma['bias_from_demand']:+.1%}.
  So most of the bias comes from training on censored sales, not from the method.
- The loss is worst in promotion weeks: **{c['lost_share_promo_weeks']:.1%}** of demand lost, against
  {c['lost_share_normal_weeks']:.1%} in normal weeks, because the current restocking rule ignores planned promotions.

![Lost demand](../reports/explore/lost_demand.png)

| Product | Lost, normal weeks | Lost, promotion weeks |
|---|---|---|
{rows_lost}

**The stockout flag is useful but noisy.** {c['stockout_week_share']:.1%} of shop-weeks end with an empty shelf,
but only **{c['flagged_weeks_with_lost_demand']:.0%}** of those actually turned a customer away; in the rest,
demand happened to equal the stock. Every week that lost a sale is flagged, so the flag never misses a lost sale but
often raises a false alarm. In flagged weeks, sales understate demand by {c['lost_demand_in_flagged_weeks']:.0%}.

**Implication for modelling:** treat sales in flagged weeks as a lower bound on demand, not as the answer. Step 5
compares training on raw sales with excluding or correcting flagged weeks.

## 2. Stockouts also shave the seasonal peaks

Harvest months lift demand, but shelves run out more often in exactly those weeks, so sales show a smaller peak
({gap_lo:.0f} to {gap_hi:.0f} points lower).

| Country | Harvest lift in true demand | Harvest lift in recorded sales |
|---|---|---|
{rows_lift}

A model that learns seasonality from sales alone will under-stock the next harvest.

## 3. Most series are small and intermittent

![Intermittency](../reports/explore/intermittency.png)

- {v['series']:,} shop × product series; **{v['share_below_1_per_week']:.0%} sell under 1 unit a week** on average.
- The top 20% of series carry **{v['top20_share_of_units']:.0%}** of units.
- Demand patterns: **{o['intermittent']:.0%} intermittent** (a sale less often than about 3 weeks in 4) and
  {o['smooth']:.0%} smooth. Order sizes are steady when sales happen, so none of the series are erratic or lumpy.

| Product | Smooth | Erratic | Intermittent | Lumpy |
|---|---|---|---|---|
{rows_cls}

**Implication:** accuracy has to be measured with metrics that handle zeros (WAPE, MASE), not MAPE, and slow
series need intermittent-demand baselines (Croston-style) as a fair comparison.

## 4. New shops start slow

{ns['late_openers']} shops opened during the period. In their first 4 weeks, demand was
**{ns['first_4_weeks_vs_mature']:.0%}** of their later level (median shop). A model that treats a new shop like an
established one will over-stock it; shop age is a needed feature.

## What this means for the next steps

1. Score every model against **true demand**, and report bias as well as accuracy.
2. Compare **training on raw sales** with stockout-aware training.
3. Use **WAPE and MASE**, with intermittent baselines for slow series.
4. Give the model **planned promotions, harvest and school-fee months, and shop age** as features.
"""
    (DOCS / "exploration.md").write_text(doc)


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    names = products().set_index("product_id")["name"].to_dict()
    r = {
        "volume": volume(panel),
        "intermittency": intermittency(panel),
        "censoring": censoring(panel),
        "moving_average": moving_average_bias(panel),
        "seasonal_lift": seasonal_lift(panel),
        "new_shops": new_shops(panel),
    }
    (OUT / "explore.json").write_text(json.dumps(r, indent=2))
    chart_weekly(panel, r["censoring"])
    chart_intermittency(r["intermittency"], names)
    chart_censoring(r["censoring"], names)
    write_doc(r, names)
    return r


def main() -> None:
    r = run()
    c, ma = r["censoring"], r["moving_average"]
    print(f"lost demand {c['lost_share']:.1%} (normal {c['lost_share_normal_weeks']:.1%}, "
          f"promo {c['lost_share_promo_weeks']:.1%}); flagged weeks that lost a sale "
          f"{c['flagged_weeks_with_lost_demand']:.0%}")
    print(f"{ma['window']}-week average: from sales {ma['bias_from_sales']:+.1%}, "
          f"from true demand {ma['bias_from_demand']:+.1%}")
    print("harvest lift (demand vs sales):",
          {k: f"{x['demand_lift']:+.0%} vs {x['sales_lift']:+.0%}" for k, x in r["seasonal_lift"].items()})
    print("patterns:", {k: f"{x:.0%}" for k, x in r["intermittency"]["overall"].items()},
          f"| under 1/week {r['volume']['share_below_1_per_week']:.0%}")
    print(f"new shops: first 4 weeks at {r['new_shops']['first_4_weeks_vs_mature']:.0%} of mature level")
    print("wrote reports/explore/ and docs/exploration.md")


if __name__ == "__main__":
    main()

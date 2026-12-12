"""Train and backtest the models, compare ways of handling stockouts, and write the scoreboard.

Writes reports/models/ (models.json, charts) and docs/models.md. Takes a few minutes.
Usage: python -m analysis.models
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from analysis.common import DOCS, REPORTS  # noqa: E402
from forecast.baselines import croston_sba, moving_average, oracle  # noqa: E402
from forecast.core import (  # noqa: E402
    bias,
    bootstrap_bias,
    bootstrap_wape_diff,
    build_panel,
    origins,
    to_long,
    wape,
)
from forecast.features import FEATURES, context, corrected_history  # noqa: E402
from forecast.models import feature_bank, gbm_forecast, ses_forecast, tune_ses  # noqa: E402

OUT = REPORTS / "models"
EM_ITERS = 2
LABELS = {
    "oracle": "Oracle (noise floor)",
    "croston_sba": "Croston (SBA)",
    "moving_average_8": "8-week average",
    "ses_raw": "Exp. smoothing on sales",
    "ses_corrected": "Exp. smoothing, stockouts corrected",
    "gbm_raw": "Boosting on sales",
    "gbm_drop": "Boosting, stockout weeks dropped",
    "gbm_em": "Boosting, stockouts treated as censored",
    "gbm_true_demand": "Boosting trained on true demand (not possible in practice)",
}
KIND = {
    "oracle": "ref", "gbm_true_demand": "ref",
    "croston_sba": "base", "moving_average_8": "base",
    "ses_raw": "model", "ses_corrected": "model", "gbm_raw": "model", "gbm_drop": "model", "gbm_em": "model",
}
BLUE, GREY, ORANGE, INK, MUTED, GRID = "#257de0", "#9c9c9c", "#f47230", "#191919", "#666666", "#e6e6e6"


def segment_scores(df: pd.DataFrame, panel, m: str) -> dict:
    y, f = df["demand"].to_numpy(), df[m].to_numpy()
    rate = df.groupby("series")["sales"].transform("mean").to_numpy()
    promo = panel.promo[df["week"].to_numpy(), df["series"].to_numpy()]
    open_week = ((panel.series["open_week_start"] - panel.weeks[0]).dt.days // 7).to_numpy()[df["series"]]
    young = (df["week"].to_numpy() - open_week) < 20
    out = {}
    for name, mask in [("promo", promo), ("no_promo", ~promo), ("fast", rate >= 1), ("slow", rate < 1),
                       ("new_shops", young), ("h1", df["h"].to_numpy() == 1)]:
        if mask.any():
            out[name] = {"wape": wape(f[mask], y[mask]), "bias": bias(f[mask], y[mask])}
    return out


def importance(model, panel, ctx, hist) -> dict:
    from forecast.features import make_features

    t = origins(panel.n_weeks)[-2]
    X = pd.concat([make_features(panel, ctx, hist, t, h) for h in (1, 2)], ignore_index=True)
    y = panel.demand[X["week"].to_numpy(), X["series"].to_numpy()]
    r = permutation_importance(model, X[FEATURES], y, scoring="neg_mean_poisson_deviance", n_repeats=3,
                               random_state=0)
    imp = pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
    return {k: float(v) for k, v in imp.head(10).items()}


def chart(scores: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    for m, x in scores.items():
        color = {"ref": GREY, "base": ORANGE, "model": BLUE}[KIND[m]]
        ax.scatter(x["bias"], x["wape"], s=46, color=color, zorder=3, edgecolor="white", linewidth=1.2)
        label = LABELS[m].replace(" (not possible in practice)", "*")
        ha, dx = ("right", -8) if (x["bias"] > -0.05 or m == "croston_sba") else ("left", 8)
        ax.annotate(label, (x["bias"], x["wape"]), xytext=(dx, 0), textcoords="offset points", fontsize=7.8,
                    color=INK, va="center", ha=ha)
    ax.axvline(0, color="#999", linewidth=0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("Bias: total forecast vs true demand (0% is best)", fontsize=8.5, color=MUTED)
    ax.set_ylabel("WAPE vs true demand (lower is better)", fontsize=8.5, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    xs = [x["bias"] for x in scores.values()]
    ax.set_xlim(min(xs) - 0.03, 0.06)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=lab)
               for c, lab in [(BLUE, "Models"), (ORANGE, "Baselines"), (GREY, "References")]]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Last 52 weeks: treating stockouts as censored moves the model toward 0% bias",
                 x=0.01, ha="left", fontsize=9.8, color=INK)
    fig.text(0.01, 0.01, "* trained on demand the business cannot observe; shows what perfect stockout handling "
             "could reach", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "accuracy_vs_bias.png")
    plt.close(fig)


def write_doc(r: dict) -> None:
    s = r["scores"]
    rows = "\n".join(
        f"| {LABELS[m]} | {x['wape']:.1%} | {x['bias']:+.1%} | {x['area_wape']:.1%} |"
        for m, x in sorted(s.items(), key=lambda kv: kv[1]["wape"])
    )
    em, raw, drop, td = s["gbm_em"], s["gbm_raw"], s["gbm_drop"], s["gbm_true_demand"]
    seg = r["segments"]
    d_cr, d_ma = r["diff_em_vs_croston"], r["diff_em_vs_ma"]
    bci = r["bias_em"]
    gap_closed = (em["bias"] - raw["bias"]) / (td["bias"] - raw["bias"])
    imp = "\n".join(f"| {k} | {v:.3f} |" for k, v in r["importance"].items())
    doc = f"""# Models and stockout handling

*Generated by `analysis/models.py`. Do not edit by hand.*

Same backtest as the baselines: {r['n_origins']} forecast dates over the last 52 weeks, 4 weeks ahead,
scored against true demand.

## Models

- **Exponential smoothing:** one smoothed level per series, with the smoothing weight picked per product on weeks
  before the test year.
- **Global gradient boosting:** one model for all 1,200 series (scikit-learn `HistGradientBoostingRegressor`,
  Poisson loss). Features: recent sales (lags, 4/8/26-week averages, share of zero weeks, recent stockouts), the
  same weeks last year, area and product averages, shop age, and what is known ahead for the target week
  (planned promotion, harvest, school fees, holidays, price change). Retrained every 12 weeks on data up to the
  forecast date.

## Three ways to handle stockouts

1. **Ignore them:** train on sales.
2. **Drop stockout weeks** from training.
3. **Treat them as censored:** in a week that ended with an empty shelf, demand was *at least* the units sold.
   Fit the model, replace those weeks' targets with the expected demand given that floor (under the model's own
   Poisson mean), and refit ({EM_ITERS} rounds, an EM-style correction). Lag features use a history corrected the
   same way from the previous 8 clean weeks, so nothing looks ahead.

A fourth model, trained on **true demand**, is not possible in practice; it shows how far perfect stockout handling
could go.

## Scoreboard

![Accuracy vs bias](../reports/models/accuracy_vs_bias.png)

| Method | WAPE | Bias | WAPE, area level |
|---|---|---|---|
{rows}

## Findings

1. **Boosting beats every baseline on accuracy.** The censored model's WAPE is {em['wape']:.1%}:
   {abs(d_cr['point']) * 100:.1f} points better than Croston (95% interval {-d_cr['hi'] * 100:.1f} to
   {-d_cr['lo'] * 100:.1f}) and {abs(d_ma['point']) * 100:.1f} points better than the 8-week average, close to the
   oracle's noise floor of {s['oracle']['wape']:.1%}.
2. **Dropping stockout weeks makes the bias worse**, {drop['bias']:+.1%} against {raw['bias']:+.1%} for ignoring them.
   The weeks that ran out were the high-demand weeks; removing them teaches the model that demand is lower than it is.
3. **Treating stockouts as censored cuts the bias** from {raw['bias']:+.1%} to **{em['bias']:+.1%}** (95% interval
   {bci['lo']:+.1%} to {bci['hi']:+.1%}), closing {gap_closed:.0%} of the gap to the model trained on true demand
   ({td['bias']:+.1%}). The rest is not recoverable from the data: the correction assumes Poisson demand, and real
   weeks are noisier. Added up to area level, where warehouses plan, the censored model is also the more accurate
   one: WAPE {em['area_wape']:.1%} against {raw['area_wape']:.1%} for the sales-trained model.
4. **The unbiased model has a higher WAPE.** The model trained on true demand scores {td['wape']:.1%}, worse than the
   biased models. WAPE rewards forecasting below the mean on skewed, intermittent data. That is why bias is reported
   next to WAPE, and why step 7 judges forecasts by the cost of the stock they lead to.
5. **Where the censored model still errs:** promotion weeks {seg['gbm_em']['promo']['bias']:+.1%} bias
   (sales-trained model: {seg['gbm_raw']['promo']['bias']:+.1%}); new shops {seg['gbm_em']['new_shops']['bias']:+.1%};
   slow series WAPE {seg['gbm_em']['slow']['wape']:.1%} against {seg['gbm_em']['fast']['wape']:.1%} for fast ones.

## What drives the model

Permutation importance on held-out weeks (drop in Poisson deviance when a feature is shuffled), top 10:

| Feature | Importance |
|---|---|
{imp}

**Choice for the next steps:** the censored boosting model. Step 6 adds prediction intervals to it.
"""
    (DOCS / "models.md").write_text(doc)


def area_wape(df: pd.DataFrame, panel, m: str) -> float:
    area = panel.series["area"].to_numpy()[df["series"].to_numpy()]
    g = df.assign(area=area).groupby(["area", "product_id", "week", "origin"])[[m, "demand"]].sum()
    return wape(g[m].to_numpy(), g["demand"].to_numpy())


def run(verbose: bool = True) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str) -> None:
        if verbose:
            print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    panel = build_panel()
    ctx = context(panel)
    corrected = corrected_history(panel)
    log("panel and corrected history ready")

    f = {
        "oracle": oracle(panel),
        "croston_sba": croston_sba(panel),
        "moving_average_8": moving_average(panel),
    }
    codes = ctx["product_codes"]
    f["ses_raw"] = ses_forecast(panel, panel.sales, tune_ses(panel, panel.sales, codes))
    f["ses_corrected"] = ses_forecast(panel, corrected, tune_ses(panel, corrected, codes))
    log("smoothing done")

    bank_raw = feature_bank(panel, ctx, panel.sales)
    bank_cor = feature_bank(panel, ctx, corrected)
    log("features built")
    f["gbm_raw"], _ = gbm_forecast(panel, bank_raw, panel.sales)
    log("boosting on sales done")
    f["gbm_drop"], _ = gbm_forecast(panel, bank_raw, panel.sales, drop_stockout_targets=True)
    log("boosting with stockout weeks dropped done")
    f["gbm_em"], em_model = gbm_forecast(panel, bank_cor, panel.sales, em_iters=EM_ITERS)
    log("censored boosting done")
    f["gbm_true_demand"], _ = gbm_forecast(panel, bank_raw, panel.demand)
    log("reference model done")

    df = to_long(panel, f)
    scores = {
        m: {"wape": wape(df[m].to_numpy(), df["demand"].to_numpy()),
            "bias": bias(df[m].to_numpy(), df["demand"].to_numpy()),
            "area_wape": area_wape(df, panel, m)}
        for m in f
    }
    segs = {m: segment_scores(df, panel, m) for m in ("gbm_raw", "gbm_em")}
    p, lo, hi = bootstrap_wape_diff(df, "gbm_em", "croston_sba")
    p2, lo2, hi2 = bootstrap_wape_diff(df, "gbm_em", "moving_average_8")
    b, blo, bhi = bootstrap_bias(df, "gbm_em")
    r = {
        "n_origins": len(origins(panel.n_weeks)),
        "scores": scores,
        "segments": segs,
        "diff_em_vs_croston": {"point": p, "lo": lo, "hi": hi},
        "diff_em_vs_ma": {"point": p2, "lo": lo2, "hi": hi2},
        "bias_em": {"point": b, "lo": blo, "hi": bhi},
        "importance": importance(em_model, panel, ctx, corrected),
    }
    (OUT / "models.json").write_text(json.dumps(r, indent=2))
    keep = ["shop_id", "product_id", "series", "origin", "h", "week", "demand", "sales", "stockout", "gbm_em"]
    (OUT.parent.parent / "data" / "backtest").mkdir(parents=True, exist_ok=True)
    df[keep].to_parquet(OUT.parent.parent / "data" / "backtest" / "gbm_em.parquet", index=False)
    chart(scores)
    write_doc(r)
    log("done")
    return r


def main() -> None:
    np.seterr(all="ignore")
    r = run()
    print(f"{'method':18} {'WAPE':>7} {'bias':>7} {'area':>7}")
    for m, x in sorted(r["scores"].items(), key=lambda kv: kv[1]["wape"]):
        print(f"{m:18} {x['wape']:>7.1%} {x['bias']:>+7.1%} {x['area_wape']:>7.1%}")
    d = r["diff_em_vs_croston"]
    print(f"WAPE(censored boosting) - WAPE(Croston): {d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    b = r["bias_em"]
    print(f"bias of censored boosting: {b['point']:+.1%} [{b['lo']:+.1%}, {b['hi']:+.1%}]")
    print("wrote reports/models/ and docs/models.md")


if __name__ == "__main__":
    main()

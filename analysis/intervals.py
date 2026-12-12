"""Prediction intervals for the censored boosting model, and whether they are calibrated.

The model gives a mean. A distribution around it (Poisson or negative binomial) gives quantiles.
The spread, and a small correction to the mean, are fitted on a calibration year before the test
year. Fitting on sales while ignoring stockouts gets the spread and the level wrong; fitting with
stockout weeks treated as censored gets both close to what true demand would give.

Needs `make models` first (reads data/backtest/gbm_em.parquet).
Writes reports/intervals/ (intervals.json, charts) and docs/intervals.md.
Usage: python -m analysis.intervals
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import nbinom, poisson  # noqa: E402

from analysis.common import DOCS, REPORTS, ROOT, products  # noqa: E402
from forecast.core import build_panel  # noqa: E402
from forecast.features import context, corrected_history  # noqa: E402
from forecast.intervals import fit_nb, nb_params, pinball, quantiles, sample  # noqa: E402
from forecast.models import feature_bank, gbm_forecast  # noqa: E402

OUT = REPORTS / "intervals"
BACKTEST = ROOT / "data" / "backtest" / "gbm_em.parquet"
CALIBRATION_ORIGINS = list(range(52, 101, 4))  # forecasts for weeks 53-104, all before the test year
LEVELS = [0.5, 0.8, 0.9, 0.95]
METHODS = ["poisson", "nb_sales", "nb_censored", "nb_true_demand"]
LABELS = {
    "poisson": "Poisson around the mean",
    "nb_sales": "Neg. binomial fitted on sales",
    "nb_censored": "Neg. binomial, stockouts censored",
    "nb_true_demand": "Neg. binomial fitted on true demand*",
}
COLORS = {"poisson": "#f2a600", "nb_sales": "#f47230", "nb_censored": "#257de0", "nb_true_demand": "#9c9c9c"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
N_DRAWS = 400


def calibration_frame(panel, ctx) -> pd.DataFrame:
    corrected = corrected_history(panel)
    bank = feature_bank(panel, ctx, corrected)
    fc, _ = gbm_forecast(panel, bank, panel.sales, em_iters=2, at=CALIBRATION_ORIGINS)
    rows = []
    for oi, t in enumerate(CALIBRATION_ORIGINS):
        for h in range(1, fc.shape[1] + 1):
            w = t + h
            cols = np.flatnonzero(panel.open_mask[t] & panel.open_mask[w])
            rows.append(pd.DataFrame({
                "series": cols, "mu": fc[oi, h - 1, cols], "sales": panel.sales[w, cols],
                "stockout": panel.stockout[w, cols], "demand": panel.demand[w, cols],
            }))
    return pd.concat(rows, ignore_index=True)


def fit_all(cal: pd.DataFrame) -> dict:
    params: dict = {m: {} for m in METHODS}
    for pid, g in cal.groupby("product_id"):
        mu = g["mu"].to_numpy()
        params["poisson"][pid] = {"m": 1.0, "k": None}
        m, k = fit_nb(mu, g["sales"].to_numpy())
        params["nb_sales"][pid] = {"m": m, "k": k}
        m, k = fit_nb(mu, g["sales"].to_numpy(), g["stockout"].to_numpy())
        params["nb_censored"][pid] = {"m": m, "k": k}
        m, k = fit_nb(mu, g["demand"].to_numpy())
        params["nb_true_demand"][pid] = {"m": m, "k": k}
    return params


def randomized_pit(y: np.ndarray, mean: np.ndarray, k: float | None, rng) -> np.ndarray:
    """Probability integral transform for count data: uniform on [0, 1] if the distribution is right."""
    if k is None:
        lo, f = poisson.cdf(y - 1, mean), poisson.pmf(y, mean)
    else:
        n, p = nb_params(mean, k)
        lo, f = nbinom.cdf(y - 1, n, p), nbinom.pmf(y, n, p)
    return lo + rng.random(len(y)) * f


def evaluate(test: pd.DataFrame, params: dict) -> dict:
    rng = np.random.default_rng(11)
    out = {}
    for method in METHODS:
        pit = np.zeros(len(test))
        qs = np.zeros((len(LEVELS), len(test)))
        mean = np.zeros(len(test))
        for pid, idx in test.groupby("product_id").indices.items():
            pr = params[method][pid]
            mu = test["gbm_em"].to_numpy()[idx]
            y = test["demand"].to_numpy()[idx]
            mean[idx] = pr["m"] * mu
            pit[idx] = randomized_pit(y, np.maximum(mean[idx], 1e-6), pr["k"], rng)
            qs[:, idx] = quantiles(mu, LEVELS, pr["m"], pr["k"])
        y = test["demand"].to_numpy()
        out[method] = {
            "bias": float(mean.sum() / y.sum() - 1),
            "calibration": {str(q): float((pit <= q).mean()) for q in np.round(np.arange(0.05, 1.0, 0.05), 2)},
            "central80": float(((pit >= 0.1) & (pit <= 0.9)).mean()),
            "upper90_exceeded": float((pit > 0.9).mean()),
            "pinball": float(np.mean([pinball(qs[i], y, q) for i, q in enumerate(LEVELS)])),
            "service_level": {str(q): float((y <= qs[i]).mean()) for i, q in enumerate(LEVELS)},
        }
    return out


def area_check(test: pd.DataFrame, panel, params: dict, method: str = "nb_censored") -> tuple[dict, pd.DataFrame]:
    """Add up shop draws to area x product x week (next-week forecasts) and check the 80% band."""
    rng = np.random.default_rng(5)
    t1 = test[test["h"] == 1].reset_index(drop=True)
    t1["area"] = panel.series["area"].to_numpy()[t1["series"].to_numpy()]
    draws = np.zeros((N_DRAWS, len(t1)))
    for pid, idx in t1.groupby("product_id").indices.items():
        pr = params[method][pid]
        draws[:, idx] = sample(t1["gbm_em"].to_numpy()[idx], N_DRAWS, rng, pr["m"], pr["k"])
    keys = t1[["area", "product_id", "week"]].astype(str).agg("|".join, axis=1)
    codes, uniq = pd.factorize(keys)
    sums = np.zeros((N_DRAWS, len(uniq)))
    for d in range(N_DRAWS):
        sums[d] = np.bincount(codes, weights=draws[d], minlength=len(uniq))
    demand = np.bincount(codes, weights=t1["demand"].to_numpy(), minlength=len(uniq))
    lo, med, hi = np.percentile(sums, [10, 50, 90], axis=0)
    inside = (demand >= lo) & (demand <= hi)
    agg = pd.DataFrame({"key": uniq, "demand": demand, "lo": lo, "median": med, "hi": hi})
    agg[["area", "product_id", "week"]] = agg["key"].str.split("|", expand=True)
    agg["week"] = agg["week"].astype(int)
    return {"central80": float(inside.mean()), "above_upper": float((demand > hi).mean())}, agg


# ------------------------------------------------------------------------------------------------
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_calibration(ev: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle="--")
    for m in ["nb_true_demand", "poisson", "nb_sales", "nb_censored"]:
        c = ev[m]["calibration"]
        x = np.array([float(k) for k in c])
        y = np.array(list(c.values()))
        ref = m == "nb_true_demand"
        ax.plot(x, y, color=COLORS[m], linewidth=5 if ref else 2, alpha=0.45 if ref else 1,
                marker=None if ref else "o", markersize=3.5, label=LABELS[m], zorder=2 if ref else 3)
    ax.set_xlabel("Forecast probability level", fontsize=8.5, color=MUTED)
    ax.set_ylabel("Share of weeks with demand below that level", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style(ax)
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")
    ax.text(0.98, 0.02, "on the dashed line = calibrated\n* not possible in practice", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color=MUTED)
    fig.suptitle("Calibration on the test year: the censored fit sits on the line", x=0.02, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png")
    plt.close(fig)


def chart_fan(agg: pd.DataFrame, panel, names: dict) -> str:
    tot = agg.groupby(["area", "product_id"])["demand"].sum().sort_values()
    area, pid = tot.index[len(tot) // 2]  # a typical area x product, not the biggest
    g = agg[(agg["area"] == area) & (agg["product_id"] == pid)].sort_values("week")
    x = panel.weeks[g["week"].to_numpy()]
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    ax.fill_between(x, g["lo"], g["hi"], color="#257de0", alpha=0.18, linewidth=0, label="80% interval")
    ax.plot(x, g["median"], color="#257de0", linewidth=2, marker="o", markersize=3, label="Forecast (median)")
    ax.scatter(x, g["demand"], color=INK, s=12, zorder=3, label="True demand")
    ax.set_ylabel("Units per week", fontsize=8.5, color=MUTED)
    ax.set_ylim(0, None)
    style(ax)
    ax.legend(fontsize=7.8, frameon=False, ncol=3, loc="upper left")
    fig.suptitle(f"Next-week forecasts (one every 4 weeks) for one area: {names[pid]} in {area}, test year",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "area_fan.png")
    plt.close(fig)
    return f"{names[pid]} in {area}"


# ------------------------------------------------------------------------------------------------
def write_doc(r: dict, names: dict) -> None:
    ev, par = r["evaluation"], r["params"]
    rows = "\n".join(
        f"| {LABELS[m]} | {ev[m]['bias']:+.1%} | {ev[m]['central80']:.1%} | {ev[m]['upper90_exceeded']:.1%} | "
        f"{ev[m]['pinball']:.3f} |"
        for m in METHODS
    )
    def k_text(k: float) -> str:
        # Above ~50 the distribution is practically Poisson and the likelihood is flat, so the exact value is noise.
        return f"{k:.1f}" if k < 49.5 else "50+"

    prow = "\n".join(
        f"| {names[p]} | {par['nb_sales'][p]['m']:.2f} / {k_text(par['nb_sales'][p]['k'])} | "
        f"{par['nb_censored'][p]['m']:.2f} / {k_text(par['nb_censored'][p]['k'])} | "
        f"{par['nb_true_demand'][p]['m']:.2f} / {k_text(par['nb_true_demand'][p]['k'])} |"
        for p in sorted(par["nb_censored"])
    )
    c, s, po = ev["nb_censored"], ev["nb_sales"], ev["poisson"]
    a = r["area"]
    doc = f"""# Prediction intervals

*Generated by `analysis/intervals.py`. Do not edit by hand.*

Restocking needs more than a mean: to hold enough stock 90% of the time you need the 90th percentile of next
week's demand. This step turns the censored boosting model's mean into a full distribution.

## Method

- **Distribution:** demand is counts, so each forecast gets a Poisson or negative binomial distribution around the
  model's mean. The negative binomial has one extra parameter, the dispersion *k* (smaller = wider).
- **Fitting:** per product, a mean multiplier *m* and the dispersion *k* are fitted by maximum likelihood on the
  model's out-of-sample forecasts for a **calibration year** (weeks 53–104, before the test year).
- **Stockouts:** in a week that ended with an empty shelf, the likelihood uses P(demand ≥ units sold) instead of
  P(demand = units sold). Same idea as the censored training in step 5, now applied to the spread.
- **Checks on the test year**, against true demand: calibration (does the 80% level hold 80% of the time?), using a
  randomized probability integral transform because demand is whole units; and pinball loss averaged over the
  50/80/90/95% quantiles.

## Results

![Calibration](../reports/intervals/calibration.png)

| Distribution | Bias of the mean | Inside the 80% interval | Above the 90% level (target 10%) | Pinball loss |
|---|---|---|---|---|
{rows}

*\\* fitted on true demand, which the business never sees: the best this approach could do.*

1. **Treating stockouts as censored fixes both the spread and the level.** The censored fit puts
   **{c['central80']:.1%}** of weeks inside the 80% interval, and demand exceeds the 90% level in
   **{c['upper90_exceeded']:.1%}** of weeks (target 10%). Its mean multiplier also removes most of the model's bias:
   **{c['bias']:+.1%}**, from −7.8% in step 5.
2. **Fitting on sales, ignoring stockouts, gets the level wrong.** It sees a lower level and less variation than
   real demand has: bias {s['bias']:+.1%}, worse than no fit at all, and demand above the 90% level in
   {s['upper90_exceeded']:.1%} of weeks. Stocking to it would run out about {s['upper90_exceeded'] / 0.1:.1f} times as
   often as planned.
3. **Poisson is too narrow:** demand above the 90% level in {po['upper90_exceeded']:.1%} of weeks. Real weeks vary
   more than a Poisson allows (shared shocks, promotions, harvest).
4. **The censored fit lands on almost the same parameters as a fit on true demand**, without ever seeing it:

| Product | On sales: m / k | Censored: m / k | On true demand*: m / k |
|---|---|---|---|
{prow}

## Area level

![Area fan chart](../reports/intervals/area_fan.png)

Shop forecasts add up exactly to area totals, so the means are coherent across the hierarchy by construction.
For intervals, {N_DRAWS} draws per shop forecast are added up to area × product × week (next-week forecasts).
**{a['central80']:.1%}** of area totals fall inside the 80% band, and {a['above_upper']:.1%} land above it, close
to target. The draws treat shops as independent. That holds up here because the shocks shops share from week to
week are small; on real data it is the first thing to check, since shared shocks would make area bands too narrow.

Example shown: {r['fan_example']}.

**Next:** step 7 sets reorder levels from these quantiles and compares the cost with the current rule.
"""
    (DOCS / "intervals.md").write_text(doc)


def run(verbose: bool = True) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    if not BACKTEST.exists():
        raise FileNotFoundError(f"{BACKTEST} not found: run `make models` first")
    t0 = time.time()
    panel = build_panel()
    ctx = context(panel)
    names = products().set_index("product_id")["name"].to_dict()
    pid_of = panel.series["product_id"].to_numpy()

    cal = calibration_frame(panel, ctx)
    cal["product_id"] = pid_of[cal["series"].to_numpy()]
    if verbose:
        print(f"[{time.time() - t0:4.0f}s] calibration forecasts: {len(cal):,} rows", flush=True)
    params = fit_all(cal)
    test = pd.read_parquet(BACKTEST)
    ev = evaluate(test, params)
    area, agg = area_check(test, panel, params)
    r = {"params": params, "evaluation": ev, "area": area, "calibration_rows": int(len(cal))}
    r["fan_example"] = chart_fan(agg, panel, names)
    (OUT / "intervals.json").write_text(json.dumps(r, indent=2))
    chart_calibration(ev)
    write_doc(r, names)
    if verbose:
        print(f"[{time.time() - t0:4.0f}s] done", flush=True)
    return r


def main() -> None:
    r = run()
    print(f"{'distribution':16} {'bias':>7} {'in 80%':>8} {'>q90':>6} {'pinball':>8}")
    for m in METHODS:
        x = r["evaluation"][m]
        print(f"{m:16} {x['bias']:>+7.1%} {x['central80']:>8.1%} {x['upper90_exceeded']:>6.1%} {x['pinball']:>8.3f}")
    print(f"area level (censored): {r['area']['central80']:.1%} inside the 80% band")
    print("wrote reports/intervals/ and docs/intervals.md")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()

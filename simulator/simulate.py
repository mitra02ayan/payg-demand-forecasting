"""Simulate weekly shop x product demand, stock and sales for a fictional PAYG solar retailer.

Every number here is invented. The simulator keeps the true demand for each
shop, product and week, so every forecast can be graded exactly. Recorded sales
are capped by stock on hand, which is what real data looks like.

Usage: python -m simulator.simulate [--out data/raw]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261212
START = pd.Timestamp("2024-01-01")  # a Monday
N_WEEKS = 156

# Three fictional countries with different harvest months (when farm income arrives).
COUNTRIES = {
    "Northland": {"harvest": (7, 8, 9), "phase": 0.0},
    "Lakeland": {"harvest": (3, 4, 10, 11), "phase": 1.6},
    "Coastland": {"harvest": (8, 9, 10), "phase": 3.1},
}
REGIONS_PER_COUNTRY = 3
AREAS_PER_REGION = 3
N_SHOPS = 200
N_LATE_OPENERS = 30
SCHOOL_FEE_MONTHS = (1, 5, 9)


@dataclass(frozen=True)
class Product:
    product_id: str
    name: str
    price: float
    unit_cost: float
    base: float  # mean weekly units in an average, mature shop
    trend: float  # growth per year
    urban: float  # demand multiplier in urban shops
    dispersion: float  # gamma shape: lower = noisier
    big_ticket: bool
    min_stock: int


PRODUCTS = [
    Product("P1", "Lantern", 2_500, 1_500, 4.0, -0.04, 0.8, 5.0, False, 2),
    Product("P2", "Home system S", 12_000, 8_000, 2.0, 0.05, 0.9, 4.0, False, 1),
    Product("P3", "Home system L", 30_000, 21_000, 0.9, 0.08, 1.0, 3.0, True, 1),
    Product("P4", "TV", 25_000, 18_000, 0.45, 0.10, 1.3, 2.0, True, 1),
    Product("P5", "Smartphone", 15_000, 11_000, 1.6, 0.25, 1.4, 3.0, True, 1),
    Product("P6", "Radio", 4_000, 2_500, 0.7, -0.06, 0.9, 3.0, False, 1),
]
# Holding stock costs about 0.4% of its value a week (capital, damage, ageing).
HOLDING_RATE_WEEK = 0.004

# Known price changes: (product, first week, price multiplier, elasticity).
PRICE_CHANGES = [("P3", 78, 0.90, -1.5), ("P5", 104, 1.08, -1.2)]

PROMO_WEEK_PROB = 0.02  # chance a promotion starts in a given area x product x week
PROMO_LENGTH = 2
PROMO_LIFT = 1.6
SHOP_WEEK_SHOCK_SD = 0.15  # shared by all products in a shop-week (weather, market days)
ORDER_COVER = 1.7  # current rule: order up to 1.7x the last 4 weeks' average sales
SUPPLY_SHORT_PROB = 0.06  # chance a delivery arrives half-filled
NEW_SHOP_RAMP_WEEKS = 10


def build_shops(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    areas = []
    for country in COUNTRIES:
        for r in range(1, REGIONS_PER_COUNTRY + 1):
            for a in range(1, AREAS_PER_REGION + 1):
                areas.append((country, f"{country[:2].upper()}-R{r}", f"{country[:2].upper()}-R{r}-A{a}"))
    area_idx = np.concatenate([np.arange(len(areas)), rng.integers(0, len(areas), N_SHOPS - len(areas))])
    rng.shuffle(area_idx)
    size = rng.lognormal(mean=-0.1, sigma=0.45, size=N_SHOPS)
    urban = rng.random(N_SHOPS) < 0.35
    open_week = np.zeros(N_SHOPS, dtype=int)
    late = rng.choice(N_SHOPS, N_LATE_OPENERS, replace=False)
    open_week[late] = rng.integers(20, 141, N_LATE_OPENERS)
    for i in range(N_SHOPS):
        country, region, area = areas[area_idx[i]]
        rows.append(
            {
                "shop_id": f"S{i + 1:03d}",
                "country": country,
                "region": region,
                "area": area,
                "urban": bool(urban[i]),
                "open_week_start": START + pd.Timedelta(weeks=int(open_week[i])),
                "_size": size[i],
                "_open": int(open_week[i]),
            }
        )
    shops = pd.DataFrame(rows).sort_values("shop_id").reset_index(drop=True)
    # Observable size band (what a planner would know), not the hidden multiplier.
    shops["size_band"] = pd.qcut(shops["_size"], 3, labels=["small", "medium", "large"]).astype(str)
    return shops


def build_calendar() -> pd.DataFrame:
    weeks = START + pd.to_timedelta(np.arange(N_WEEKS) * 7, unit="D")
    rows = []
    for country, cfg in COUNTRIES.items():
        for w, ws in enumerate(weeks):
            mid = ws + pd.Timedelta(days=3)
            rows.append(
                {
                    "country": country,
                    "week": w,
                    "week_start": ws,
                    "harvest": mid.month in cfg["harvest"],
                    "school_fees": mid.month in SCHOOL_FEE_MONTHS,
                    "holiday": mid.month == 12 and mid.day >= 10,
                }
            )
    return pd.DataFrame(rows)


def build_promotions(rng: np.random.Generator, areas: list[str]) -> pd.DataFrame:
    rows = []
    for area in areas:
        for p in PRODUCTS:
            w = 0
            while w < N_WEEKS:
                if rng.random() < PROMO_WEEK_PROB:
                    for k in range(PROMO_LENGTH):
                        if w + k < N_WEEKS:
                            rows.append({"area": area, "product_id": p.product_id, "week": w + k})
                    w += PROMO_LENGTH + 4  # no back-to-back promotions
                else:
                    w += 1
    promos = pd.DataFrame(rows)
    promos["week_start"] = START + pd.to_timedelta(promos["week"] * 7, unit="D")
    return promos


def price_multipliers() -> tuple[np.ndarray, np.ndarray]:
    """Return (price index, demand multiplier) arrays of shape (weeks, products)."""
    price_idx = np.ones((N_WEEKS, len(PRODUCTS)))
    demand = np.ones((N_WEEKS, len(PRODUCTS)))
    pidx = {p.product_id: j for j, p in enumerate(PRODUCTS)}
    for pid, week, mult, elasticity in PRICE_CHANGES:
        j = pidx[pid]
        price_idx[week:, j] *= mult
        demand[week:, j] *= mult**elasticity
    return price_idx, demand


def simulate(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    shops = build_shops(rng)
    calendar = build_calendar()
    promos = build_promotions(rng, sorted(shops["area"].unique()))
    price_idx, price_demand = price_multipliers()

    S, P, W = len(shops), len(PRODUCTS), N_WEEKS
    base = np.array([p.base for p in PRODUCTS])
    trend = np.array([p.trend for p in PRODUCTS])
    urban_mult = np.array([p.urban for p in PRODUCTS])
    k = np.array([p.dispersion for p in PRODUCTS])
    big = np.array([p.big_ticket for p in PRODUCTS])
    is_lantern = np.array([p.product_id == "P1" for p in PRODUCTS])
    tv_radio_phone = np.array([p.product_id in ("P4", "P5", "P6") for p in PRODUCTS])
    min_stock = np.array([p.min_stock for p in PRODUCTS])

    size = shops["_size"].to_numpy()
    urban = shops["urban"].to_numpy()
    open_w = shops["_open"].to_numpy()
    country = shops["country"].to_numpy()
    shop_static = size[:, None] * np.where(urban[:, None], urban_mult[None, :], 1.0)  # (S, P)

    cal = calendar.set_index(["country", "week"])
    promo_set = set(zip(promos["area"], promos["product_id"], promos["week"], strict=True))
    area = shops["area"].to_numpy()
    pids = [p.product_id for p in PRODUCTS]

    expected = np.zeros((W, S, P))
    demand = np.zeros((W, S, P), dtype=int)
    sales = np.zeros((W, S, P), dtype=int)
    stock_start = np.zeros((W, S, P), dtype=int)
    delivered = np.zeros((W, S, P), dtype=int)
    promo_flag = np.zeros((W, S, P), dtype=bool)

    carry = np.zeros((S, P), dtype=int)
    incoming = np.zeros((S, P), dtype=int)
    history: list[np.ndarray] = []

    for w in range(W):
        years = w / 52.0
        woy = (w % 52) / 52.0
        season = np.zeros((S, P))
        for c, cfg in COUNTRIES.items():
            row = cal.loc[(c, w)]
            m = np.ones(P)
            m *= 1 + 0.08 * np.sin(2 * np.pi * woy + cfg["phase"])
            if row["harvest"]:
                m *= np.where(is_lantern, 1.15, 1.30)
            if row["school_fees"]:
                m *= np.where(big, 0.85, 0.95)
            if row["holiday"]:
                m *= np.where(tv_radio_phone, 1.30, 1.10)
            season[country == c] = m

        age = w - open_w
        active = age >= 0
        # Shops open from the start are mature; late openers build up over ~10 weeks.
        ramp = np.where(open_w == 0, 1.0, 1 - np.exp(-(age + 1) / NEW_SHOP_RAMP_WEEKS))
        ramp = np.where(active, ramp, 0.0)
        promo = np.zeros((S, P), dtype=bool)
        for i in range(S):
            for j, pid in enumerate(pids):
                promo[i, j] = (area[i], pid, w) in promo_set
        lam = (
            base[None, :]
            * shop_static
            * (1 + trend[None, :]) ** years
            * season
            * price_demand[w][None, :]
            * np.where(promo, PROMO_LIFT, 1.0)
            * ramp[:, None]
        )
        shock = rng.lognormal(-0.5 * SHOP_WEEK_SHOCK_SD**2, SHOP_WEEK_SHOCK_SD, size=S)[:, None]
        gamma = rng.gamma(k[None, :], (lam * shock) / k[None, :])
        d = rng.poisson(gamma)
        d[~active] = 0

        # Stock: new shops get an opening delivery; others receive last week's order.
        if w == 0:
            stock = np.maximum(min_stock[None, :], np.ceil(ORDER_COVER * lam)).astype(int)
        else:
            stock = carry + incoming
            opening = active & (age == 0)
            initial = np.maximum(min_stock, np.ceil(ORDER_COVER * base * 0.6)).astype(int)
            stock[opening] = initial
        stock[~active] = 0

        sold = np.minimum(d, stock)
        end = stock - sold

        expected[w] = lam
        demand[w] = d
        sales[w] = sold
        stock_start[w] = stock
        delivered[w] = stock - (carry if w > 0 else 0)
        promo_flag[w] = promo

        # Current ordering rule: it only sees sales, not demand, and ignores promotions.
        history.append(np.where(active[:, None], sold, -1))
        recent = np.stack(history[-4:])
        valid = recent >= 0
        avg = np.where(valid.sum(0) > 0, np.where(valid, recent, 0).sum(0) / np.maximum(valid.sum(0), 1), 0.0)
        target = np.maximum(min_stock[None, :], np.ceil(ORDER_COVER * avg + 0.5)).astype(int)
        order = np.maximum(0, target - end)
        short = rng.random((S, P)) < SUPPLY_SHORT_PROB
        order = np.where(short, order // 2, order)
        incoming = np.where(active[:, None], order, 0)
        carry = end

    week_starts = START + pd.to_timedelta(np.arange(W) * 7, unit="D")
    ww, ss, pp = np.meshgrid(np.arange(W), np.arange(S), np.arange(P), indexing="ij")
    flat = pd.DataFrame(
        {
            "week": ww.ravel(),
            "shop_idx": ss.ravel(),
            "product_idx": pp.ravel(),
            "expected_demand": expected.ravel(),
            "true_demand": demand.ravel(),
            "sales_units": sales.ravel(),
            "stock_start": stock_start.ravel(),
            "delivered": delivered.ravel(),
            "promo": promo_flag.ravel(),
        }
    )
    flat = flat[flat["week"] >= open_w[flat["shop_idx"]]].copy()
    flat["week_start"] = week_starts[flat["week"].to_numpy()]
    flat["shop_id"] = shops["shop_id"].to_numpy()[flat["shop_idx"]]
    flat["product_id"] = np.array(pids)[flat["product_idx"]]
    flat["stock_end"] = flat["stock_start"] - flat["sales_units"]
    flat["stockout"] = flat["stock_end"] == 0  # observable: the shelf was empty at week end

    keys = ["shop_id", "product_id", "week_start"]
    sales_df = flat[keys + ["sales_units", "stock_start", "delivered", "stock_end", "stockout"]]
    truth_df = flat[keys + ["true_demand", "expected_demand"]]

    products = pd.DataFrame(
        [
            {
                "product_id": p.product_id,
                "name": p.name,
                "price": p.price,
                "unit_cost": p.unit_cost,
                "margin": p.price - p.unit_cost,
                "holding_cost_week": round(HOLDING_RATE_WEEK * p.unit_cost, 2),
            }
            for p in PRODUCTS
        ]
    )
    prices = pd.DataFrame(
        [
            {"product_id": p.product_id, "week_start": week_starts[w], "price": round(p.price * price_idx[w, j], 2)}
            for j, p in enumerate(PRODUCTS)
            for w in range(W)
        ]
    )
    return {
        "shops": shops.drop(columns=["_size", "_open"]),
        "products": products,
        "calendar": calendar.drop(columns=["week"]),
        "promotions": promos[["area", "product_id", "week_start"]],
        "prices": prices,
        "sales": sales_df.sort_values(keys).reset_index(drop=True),
        "truth": truth_df.sort_values(keys).reset_index(drop=True),
    }


def summary(tables: dict[str, pd.DataFrame]) -> dict:
    s, t = tables["sales"], tables["truth"]
    lost = (t["true_demand"] - s["sales_units"]).sum()
    by_p = (
        s.merge(t, on=["shop_id", "product_id", "week_start"])
        .groupby("product_id")
        .agg(
            mean_sales=("sales_units", "mean"),
            zero_weeks=("sales_units", lambda x: (x == 0).mean()),
            stockout_weeks=("stockout", "mean"),
            demand=("true_demand", "sum"),
            sold=("sales_units", "sum"),
        )
    )
    by_p["lost_share"] = 1 - by_p["sold"] / by_p["demand"]
    return {
        "rows": {k: len(v) for k, v in tables.items()},
        "series": int(s.groupby(["shop_id", "product_id"]).ngroups),
        "lost_demand_share": round(float(lost / t["true_demand"].sum()), 4),
        "stockout_week_share": round(float(s["stockout"].mean()), 4),
        "by_product": by_p.round(3).drop(columns=["demand", "sold"]).to_dict(orient="index"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    t0 = time.time()
    tables = simulate()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    info = summary(tables)
    (out / "summary.json").write_text(json.dumps(info, indent=2, default=str))
    print("rows:", json.dumps(info["rows"]))
    print(f"series: {info['series']:,}  lost demand: {info['lost_demand_share']:.1%}  "
          f"stockout weeks: {info['stockout_week_share']:.1%}")
    print(f"{'product':8} {'mean sales':>10} {'zero weeks':>10} {'stockout':>9} {'lost':>6}")
    for pid, r in info["by_product"].items():
        print(
            f"{pid:8} {r['mean_sales']:>10.2f} {r['zero_weeks']:>10.1%} "
            f"{r['stockout_weeks']:>9.1%} {r['lost_share']:>6.1%}"
        )
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

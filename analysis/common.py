"""Shared paths and data loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
KEYS = ["shop_id", "product_id", "week_start"]
MATURE_AFTER_WEEKS = 20


def read(name: str) -> pd.DataFrame:
    path = RAW / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `make simulate` first")
    return pd.read_parquet(path)


def products() -> pd.DataFrame:
    return read("products")


def load_panel() -> pd.DataFrame:
    """One row per shop, product and week: sales, stock, true demand and known context."""
    shops = read("shops")
    panel = read("sales").merge(read("truth"), on=KEYS)
    panel = panel.merge(shops, on="shop_id")
    promos = read("promotions").assign(promo=True)
    panel = panel.merge(promos, on=["area", "product_id", "week_start"], how="left")
    panel["promo"] = panel["promo"].fillna(False).astype(bool)
    cal = read("calendar")
    panel = panel.merge(cal, on=["country", "week_start"], how="left")
    first_week = shops["open_week_start"].min()
    panel["late_opener"] = panel["open_week_start"] > first_week
    age = (panel["week_start"] - panel["open_week_start"]).dt.days // 7
    panel["mature"] = ~panel["late_opener"] | (age >= MATURE_AFTER_WEEKS)
    return panel.sort_values(KEYS).reset_index(drop=True)

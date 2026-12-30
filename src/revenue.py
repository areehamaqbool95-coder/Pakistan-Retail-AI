"""Exact revenue computation: gross = units*price_pkr, discount = gross*discount_pct/100, net = gross-discount.

Uses Decimal arithmetic row-by-row so repeated summation across thousands of
rows cannot drift away from the exact value, then exposes both a precise
Decimal-backed DataFrame and convenience float columns for charting/JSON.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from src.schemas import REALIZED_SALES_STATUSES


def _to_decimal_cents(value) -> Decimal:
    return Decimal(str(value))


def join_orders_products(orders: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Many-to-one join: each order row maps to exactly one product row."""
    merged = orders.merge(products, on="product_id", how="left", validate="many_to_one")
    if merged["product_name"].isna().any():
        raise ValueError(
            "Join produced unmatched product_id rows; data_validation should have removed these."
        )
    return merged


def compute_revenue(merged: pd.DataFrame) -> pd.DataFrame:
    out = merged.copy()
    gross, discount, net = [], [], []
    for units, price, pct in zip(out["units"], out["price_pkr"], out["discount_pct"]):
        g = _to_decimal_cents(units) * _to_decimal_cents(price)
        d = (g * _to_decimal_cents(pct) / Decimal(100)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        n = (g - d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        gross.append(g)
        discount.append(d)
        net.append(n)
    out["gross_pkr_exact"] = gross
    out["discount_pkr_exact"] = discount
    out["net_pkr_exact"] = net
    out["gross_pkr"] = [float(v) for v in gross]
    out["discount_pkr"] = [float(v) for v in discount]
    out["net_pkr"] = [float(v) for v in net]
    out["is_realized_sale"] = out["status"].isin(REALIZED_SALES_STATUSES)
    return out


def _sum_exact(series: pd.Series) -> float:
    total = sum((v for v in series), Decimal(0))
    return float(total)


def apply_filters(
    df: pd.DataFrame,
    status: str | None = None,
    channel: str | None = None,
    city: str | None = None,
    product_id: int | None = None,
    category: str | None = None,
    month: str | None = None,
) -> pd.DataFrame:
    out = df
    if status:
        out = out[out["status"] == status]
    if channel:
        out = out[out["channel"] == channel]
    if city:
        out = out[out["city"] == city]
    if product_id is not None:
        out = out[out["product_id"] == product_id]
    if category:
        out = out[out["category"] == category]
    if month:
        out = out[out["month"] == month]
    return out


def revenue_summary(df_with_revenue: pd.DataFrame, realized_only: bool = True) -> dict:
    """Headline KPIs. realized_only=True is the default "completed sales" KPI;
    realized_only=False reports the all-status discounted order value (never
    presented as collected cash - see docs/DATA_DICTIONARY.md)."""
    scope = (
        df_with_revenue[df_with_revenue["is_realized_sale"]]
        if realized_only
        else df_with_revenue
    )
    n = len(scope)
    return {
        "scope": "completed_only" if realized_only else "all_status",
        "order_count": int(n),
        "units": int(scope["units"].sum()) if n else 0,
        "gross_pkr": _sum_exact(scope["gross_pkr_exact"]) if n else 0.0,
        "discount_pkr": _sum_exact(scope["discount_pkr_exact"]) if n else 0.0,
        "net_pkr": _sum_exact(scope["net_pkr_exact"]) if n else 0.0,
        "average_order_value_pkr": (_sum_exact(scope["net_pkr_exact"]) / n)
        if n
        else 0.0,
    }


def group_net_by(
    df_with_revenue: pd.DataFrame, by: str, realized_only: bool = True
) -> list[dict]:
    scope = (
        df_with_revenue[df_with_revenue["is_realized_sale"]]
        if realized_only
        else df_with_revenue
    )
    if scope.empty:
        return []
    agg = scope.groupby(by, as_index=False).agg(
        net_pkr=("net_pkr", "sum"),
        gross_pkr=("gross_pkr", "sum"),
        discount_pkr=("discount_pkr", "sum"),
        units=("units", "sum"),
        order_count=("units", "count"),
    )
    agg = agg.sort_values("net_pkr", ascending=False, kind="stable").reset_index(
        drop=True
    )
    return agg.to_dict(orient="records")


def status_breakdown(df_with_revenue: pd.DataFrame) -> list[dict]:
    agg = df_with_revenue.groupby("status", as_index=False).agg(
        order_count=("order_id", "count"),
        units=("units", "sum"),
        gross_pkr=("gross_pkr", "sum"),
        discount_pkr=("discount_pkr", "sum"),
        net_pkr=("net_pkr", "sum"),
    )
    return agg.to_dict(orient="records")

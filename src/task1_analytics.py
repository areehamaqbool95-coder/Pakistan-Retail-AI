"""Task 1 orchestration: clean -> join -> compute revenue -> classify reviews
-> compute defect rates -> assemble the analytics artefacts consumed by the
API, the frontend, and scripts/run_all.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import DATA_ROOT, OUTPUT_DIR, TABLES_DIR
from src.data_validation import load_and_clean
from src.revenue import (
    compute_revenue,
    group_net_by,
    join_orders_products,
    revenue_summary,
    status_breakdown,
)
from src.task1_classifier import classify_reviews_df


def compute_defect_rates(
    classified_reviews: pd.DataFrame, orders: pd.DataFrame, products: pd.DataFrame
) -> list[dict]:
    """defect review rate = defect review count / all reviews for that product x 100.

    Denominator is ALL reviews linkable to the product (any category), not
    just completed-order reviews, per the rubric's definition. Reviews whose
    order could not be matched (orphans) are excluded from this product-level
    rate since they cannot be attributed to a product.
    """
    linked = (
        classified_reviews[classified_reviews["order_matched"]]
        .merge(orders[["order_id", "product_id"]], on="order_id", how="left")
        .merge(products[["product_id", "product_name"]], on="product_id", how="left")
    )

    total_by_product = linked.groupby("product_name").size()
    defect_by_product = (
        linked[linked["category"] == "Product Defect"].groupby("product_name").size()
    )

    rows = []
    for product_name in products["product_name"]:
        total_n = int(total_by_product.get(product_name, 0))
        defect_n = int(defect_by_product.get(product_name, 0))
        rate = round((defect_n / total_n * 100), 4) if total_n > 0 else 0.0
        rows.append(
            {
                "product_name": product_name,
                "defect_reviews": defect_n,
                "total_reviews": total_n,
                "rate_pct": rate,
            }
        )
    # Deterministic sort: rate desc, then defect count desc, then name asc.
    rows.sort(key=lambda r: (-r["rate_pct"], -r["defect_reviews"], r["product_name"]))
    return rows


def compute_defect_order_rate(
    classified_reviews: pd.DataFrame, orders: pd.DataFrame, products: pd.DataFrame
) -> list[dict]:
    """Separately-named rate: share of COMPLETED orders per product that have
    at least one linked defect review. Not to be confused with the review-
    level defect rate above - this uses completed orders as the denominator.
    """
    completed_orders = orders[orders["status"] == "Completed"][
        ["order_id", "product_id"]
    ]
    defect_order_ids = set(
        classified_reviews[
            (classified_reviews["category"] == "Product Defect")
            & classified_reviews["order_matched"]
        ]["order_id"]
    )
    completed_orders = completed_orders.copy()
    completed_orders["has_defect_review"] = completed_orders["order_id"].isin(
        defect_order_ids
    )
    agg = (
        completed_orders.groupby("product_id")
        .agg(
            completed_orders=("order_id", "count"),
            defect_reported_orders=("has_defect_review", "sum"),
        )
        .reset_index()
    )
    agg = agg.merge(
        products[["product_id", "product_name"]], on="product_id", how="left"
    )
    agg["defect_reported_order_rate_pct"] = agg.apply(
        lambda r: round(r["defect_reported_orders"] / r["completed_orders"] * 100, 4)
        if r["completed_orders"]
        else 0.0,
        axis=1,
    )
    agg = agg.sort_values(
        ["defect_reported_order_rate_pct", "product_name"], ascending=[False, True]
    )
    return agg[
        [
            "product_name",
            "defect_reported_orders",
            "completed_orders",
            "defect_reported_order_rate_pct",
        ]
    ].to_dict(orient="records")


def run_pipeline(data_root: Path = DATA_ROOT, write_outputs: bool = True) -> dict:
    orders, products, reviews, validation_report = load_and_clean(data_root)
    merged = join_orders_products(orders, products)
    merged = compute_revenue(merged)

    classified = classify_reviews_df(reviews)

    defect_rates = compute_defect_rates(classified, orders, products)
    defect_order_rates = compute_defect_order_rate(classified, orders, products)

    revenue_completed = revenue_summary(merged, realized_only=True)
    revenue_all_status = revenue_summary(merged, realized_only=False)

    analytics = {
        "date_range": {
            "min": validation_report.date_min,
            "max": validation_report.date_max,
        },
        "data_quality": validation_report.to_dict(),
        "revenue": {
            "completed_only": revenue_completed,
            "all_status": revenue_all_status,
            "monthly_net_pkr": group_net_by(merged, "month", realized_only=True),
            "by_product": group_net_by(merged, "product_name", realized_only=True),
            "by_city": [
                dict(city=r["city"], **{k: v for k, v in r.items() if k != "city"})
                for r in group_net_by(merged, "city", realized_only=True)
            ],
            "by_category": group_net_by(merged, "category", realized_only=True),
            "by_channel": group_net_by(merged, "channel", realized_only=True),
            "status_breakdown": status_breakdown(merged),
        },
        "products": {
            "total": validation_report.products_total,
            "categories": validation_report.product_categories,
            "units_by_product_completed": sorted(
                [
                    {"product_name": r["product_name"], "units": r["units"]}
                    for r in group_net_by(merged, "product_name", realized_only=True)
                ],
                key=lambda r: -r["units"],
            ),
        },
        "reviews": {
            "total": validation_report.reviews_total,
            "category_counts": classified["category"].value_counts().to_dict(),
            "needs_review_count": int(classified["needs_review"].sum()),
            "defect_rates": defect_rates,
            "defect_reported_order_rates": defect_order_rates,
        },
    }

    classified_out = classified.merge(
        orders[["order_id", "product_id"]], on="order_id", how="left"
    )
    classified_out = classified_out.merge(
        products[["product_id", "product_name"]], on="product_id", how="left"
    )

    if write_outputs:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        classified_out.to_csv(OUTPUT_DIR / "classified_reviews.csv", index=False)
        (OUTPUT_DIR / "analytics_summary.json").write_text(
            json.dumps(analytics, indent=2, default=str), encoding="utf-8"
        )
        (OUTPUT_DIR / "validation_report.json").write_text(
            json.dumps(validation_report.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        merged.drop(
            columns=["gross_pkr_exact", "discount_pkr_exact", "net_pkr_exact"]
        ).to_csv(TABLES_DIR / "orders_cleaned_joined.csv", index=False)

    return {
        "analytics": analytics,
        "orders": orders,
        "products": products,
        "reviews": reviews,
        "merged": merged,
        "classified_reviews": classified_out,
        "validation_report": validation_report,
    }

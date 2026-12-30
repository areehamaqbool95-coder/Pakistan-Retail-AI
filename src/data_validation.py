"""Schema validation and deterministic cleaning for orders/products/reviews.

Design goals (see CLAUDE_CODE_MASTER_PROMPT.md section 2):
  - Validate required columns, primary keys, foreign keys, allowed statuses,
    dates, numeric ranges and uniqueness before any revenue math runs.
  - Remove only *exact* full-row duplicate orders; never silently impute
    missing prices/units to 0/1 - invalid rows are quarantined with a
    documented reason and reported, not blended into the clean totals.
  - Preserve all 1,200 reviews and their unique IDs even if a referenced
    order is missing/quarantined (flagged as an orphan, not dropped).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.schemas import (
    ALLOWED_CHANNELS,
    ALLOWED_CITIES,
    ALLOWED_STATUSES,
    MAX_DISCOUNT_PCT,
    MAX_UNITS,
    MIN_DISCOUNT_PCT,
    MIN_UNITS,
    ORDERS_COLUMNS,
    PRODUCTS_COLUMNS,
    REVIEWS_COLUMNS,
)


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    scope: str
    code: str
    message: str
    count: int = 1

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "scope": self.scope,
            "code": self.code,
            "message": self.message,
            "count": self.count,
        }


@dataclass
class ValidationReport:
    raw_order_rows: int = 0
    exact_duplicate_rows_removed: int = 0
    conflicting_duplicate_order_ids_quarantined: int = 0
    invalid_rows_quarantined: int = 0
    cleaned_order_rows: int = 0
    status_counts: dict = field(default_factory=dict)
    channel_counts: dict = field(default_factory=dict)
    city_counts: dict = field(default_factory=dict)
    null_counts_raw: dict = field(default_factory=dict)
    date_min: str | None = None
    date_max: str | None = None
    products_total: int = 0
    product_categories: int = 0
    reviews_total: int = 0
    reviews_unique_ids: int = 0
    orphan_reviews: int = 0
    duplicate_review_ids: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self, severity: str, scope: str, code: str, message: str, count: int = 1
    ) -> None:
        self.issues.append(ValidationIssue(severity, scope, code, message, count))

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "issues"}
        d["issues"] = [i.to_dict() for i in self.issues]
        return d


def _require_columns(df: pd.DataFrame, required: list[str], scope: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{scope}.csv is missing required columns: {missing}. Found: {list(df.columns)}"
        )


def load_and_clean(
    data_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ValidationReport]:
    report = ValidationReport()

    orders_raw = pd.read_csv(data_root / "orders.csv")
    products_raw = pd.read_csv(data_root / "products.csv")
    reviews_raw = pd.read_csv(data_root / "reviews.csv")

    _require_columns(orders_raw, ORDERS_COLUMNS, "orders")
    _require_columns(products_raw, PRODUCTS_COLUMNS, "products")
    _require_columns(reviews_raw, REVIEWS_COLUMNS, "reviews")

    report.raw_order_rows = len(orders_raw)
    report.null_counts_raw = orders_raw.isna().sum().to_dict()

    # --- Step 1: remove EXACT full-row duplicate orders only ---------------
    exact_dupe_mask = orders_raw.duplicated(keep="first")
    report.exact_duplicate_rows_removed = int(exact_dupe_mask.sum())
    orders = orders_raw.loc[~exact_dupe_mask].copy()
    if report.exact_duplicate_rows_removed:
        report.add(
            "warning",
            "orders",
            "exact_duplicate_rows",
            f"Removed {report.exact_duplicate_rows_removed} exact duplicate order rows (all columns identical).",
            report.exact_duplicate_rows_removed,
        )

    quarantine_frames: list[pd.DataFrame] = []

    # --- Step 2: conflicting duplicate order_id (same ID, different data) --
    id_group_sizes = orders.groupby("order_id")["order_id"].transform("size")
    conflicting_mask = id_group_sizes > 1
    if conflicting_mask.any():
        conflicting = orders.loc[conflicting_mask].copy()
        conflicting["_quarantine_reason"] = "conflicting_duplicate_order_id"
        quarantine_frames.append(conflicting)
        report.conflicting_duplicate_order_ids_quarantined = int(conflicting_mask.sum())
        report.add(
            "error",
            "orders",
            "conflicting_duplicate_order_id",
            f"Quarantined {int(conflicting_mask.sum())} rows sharing an order_id with non-identical field values; "
            "cannot determine which version is correct without source-of-truth tie-break.",
            int(conflicting_mask.sum()),
        )
        orders = orders.loc[~conflicting_mask].copy()

    def _quarantine(mask: pd.Series, reason: str, message: str) -> None:
        nonlocal orders
        if not mask.any():
            return
        bad = orders.loc[mask].copy()
        bad["_quarantine_reason"] = reason
        quarantine_frames.append(bad)
        report.add("error", "orders", reason, message, int(mask.sum()))
        orders = orders.loc[~mask].copy()

    # --- Step 3: structural validation (never silently imputed) ------------
    parsed_dates = pd.to_datetime(
        orders["order_date"], errors="coerce", format="%Y-%m-%d"
    )
    _quarantine(
        parsed_dates.isna(),
        "invalid_order_date",
        "order_date could not be parsed as YYYY-MM-DD.",
    )
    orders["order_date_parsed"] = (
        parsed_dates.loc[orders.index] if len(orders) else parsed_dates
    )

    units_numeric = pd.to_numeric(orders["units"], errors="coerce")
    bad_units = (
        units_numeric.isna()
        | ~np.isfinite(units_numeric)
        | (units_numeric < MIN_UNITS)
        | (units_numeric > MAX_UNITS)
        | (units_numeric % 1 != 0)
    )
    _quarantine(
        bad_units,
        "invalid_units",
        f"units must be a finite integer in [{MIN_UNITS}, {MAX_UNITS}].",
    )

    disc_numeric = pd.to_numeric(orders["discount_pct"], errors="coerce")
    bad_disc = (
        disc_numeric.isna()
        | ~np.isfinite(disc_numeric)
        | (disc_numeric < MIN_DISCOUNT_PCT)
        | (disc_numeric > MAX_DISCOUNT_PCT)
    )
    _quarantine(
        bad_disc,
        "invalid_discount_pct",
        f"discount_pct must be finite in [{MIN_DISCOUNT_PCT}, {MAX_DISCOUNT_PCT}].",
    )

    bad_status = ~orders["status"].isin(ALLOWED_STATUSES)
    _quarantine(
        bad_status,
        "invalid_status",
        f"status must be one of {sorted(ALLOWED_STATUSES)}.",
    )

    bad_pk = orders["product_id"].isna()
    _quarantine(bad_pk, "missing_product_id", "product_id is null.")

    missing_fk = ~orders["product_id"].isin(products_raw["product_id"])
    _quarantine(
        missing_fk, "missing_product_fk", "product_id does not exist in products.csv."
    )

    # Non-critical dimensions: flag but keep the row (does not affect revenue math)
    unknown_channel = ~orders["channel"].isin(ALLOWED_CHANNELS)
    if unknown_channel.any():
        report.add(
            "warning",
            "orders",
            "unknown_channel",
            f"{int(unknown_channel.sum())} rows have a channel outside {sorted(ALLOWED_CHANNELS)}.",
            int(unknown_channel.sum()),
        )
    unknown_city = ~orders["city"].isin(ALLOWED_CITIES)
    if unknown_city.any():
        report.add(
            "warning",
            "orders",
            "unknown_city",
            f"{int(unknown_city.sum())} rows have a city outside {sorted(ALLOWED_CITIES)}.",
            int(unknown_city.sum()),
        )

    report.invalid_rows_quarantined = (
        sum(len(f) for f in quarantine_frames)
        - report.conflicting_duplicate_order_ids_quarantined
    )

    if quarantine_frames:
        out_dir = data_root.parent / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(quarantine_frames, ignore_index=True).to_csv(
            out_dir / "quarantined_orders.csv", index=False
        )

    orders["units"] = pd.to_numeric(orders["units"], errors="raise").astype(int)
    orders["discount_pct"] = pd.to_numeric(
        orders["discount_pct"], errors="raise"
    ).astype(int)
    orders["month"] = orders["order_date_parsed"].dt.to_period("M").astype(str)

    report.cleaned_order_rows = len(orders)
    report.status_counts = orders["status"].value_counts().to_dict()
    report.channel_counts = orders["channel"].value_counts().to_dict()
    report.city_counts = orders["city"].value_counts().to_dict()
    if len(orders):
        report.date_min = str(orders["order_date_parsed"].min().date())
        report.date_max = str(orders["order_date_parsed"].max().date())

    # --- Products -----------------------------------------------------------
    products = products_raw.copy()
    dup_products = products.duplicated(subset=["product_id"], keep="first")
    if dup_products.any():
        report.add(
            "error",
            "products",
            "duplicate_product_id",
            f"Dropped {int(dup_products.sum())} duplicate product_id rows.",
            int(dup_products.sum()),
        )
        products = products.loc[~dup_products].copy()
    bad_price = ~np.isfinite(pd.to_numeric(products["price_pkr"], errors="coerce")) | (
        pd.to_numeric(products["price_pkr"], errors="coerce") < 0
    )
    if bad_price.any():
        report.add(
            "error",
            "products",
            "invalid_price",
            f"{int(bad_price.sum())} products have a non-finite or negative price_pkr.",
            int(bad_price.sum()),
        )
        products = products.loc[~bad_price].copy()
    report.products_total = len(products)
    report.product_categories = products["category"].nunique()

    # --- Reviews: always preserved, never dropped for a missing order ------
    reviews = reviews_raw.copy()
    report.reviews_total = len(reviews)
    report.reviews_unique_ids = reviews["review_id"].nunique()
    dup_review_ids = reviews.duplicated(subset=["review_id"], keep="first")
    report.duplicate_review_ids = int(dup_review_ids.sum())
    if report.duplicate_review_ids:
        report.add(
            "warning",
            "reviews",
            "duplicate_review_id",
            f"{report.duplicate_review_ids} review_id values repeat; kept all rows, flagged for audit.",
            report.duplicate_review_ids,
        )

    valid_order_ids = set(orders["order_id"].unique())
    reviews["order_matched"] = reviews["order_id"].isin(valid_order_ids)
    report.orphan_reviews = int((~reviews["order_matched"]).sum())
    if report.orphan_reviews:
        report.add(
            "warning",
            "reviews",
            "orphan_review",
            f"{report.orphan_reviews} reviews reference an order_id absent from the cleaned orders table (kept for classification; excluded from order-linked joins).",
            report.orphan_reviews,
        )

    return orders, products, reviews, report

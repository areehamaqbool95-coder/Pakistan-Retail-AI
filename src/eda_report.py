"""Generates outputs/EDA_REPORT.md - a concise, observation-only EDA summary.

No invented business causes: every statement here is either a direct
re-statement of a computed number, or an explicitly flagged limitation.
"""

from __future__ import annotations

from datetime import datetime, timezone

from src.config import OUTPUT_DIR


def build_eda_report(analytics: dict) -> str:
    dq = analytics["data_quality"]
    rev = analytics["revenue"]
    rv = analytics["reviews"]
    dr = analytics["date_range"]

    top_products = rev["by_product"][:5]
    top_products_lines = "\n".join(
        f"| {i+1} | {p['product_name']} | PKR {p['net_pkr']:,.0f} | {p['units']:,} |"
        for i, p in enumerate(top_products)
    )
    defect_lines = "\n".join(
        f"| {d['product_name']} | {d['defect_reviews']} | {d['total_reviews']} | {d['rate_pct']:.2f}% |"
        for d in rv["defect_rates"][:5]
    )
    status_lines = "\n".join(
        f"| {s['status']} | {s['order_count']:,} | {s['units']:,} | PKR {s['net_pkr']:,.0f} |"
        for s in rev["status_breakdown"]
    )
    issue_lines = (
        "\n".join(
            f"- **[{i['severity'].upper()}][{i['scope']}/{i['code']}]** {i['message']}"
            for i in dq["issues"]
        )
        or "- No validation issues raised beyond the exact-duplicate removal above."
    )

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return f"""# Exploratory Data Analysis Report

Generated: {generated} (regenerated on every pipeline run from the live CSVs in `Hackathon/`; numbers are computed, not hardcoded)

## 1. Scope and data quality

- Order window: **{dr['min']} to {dr['max']}**.
- Raw order rows: **{dq['raw_order_rows']:,}**. Exact full-row duplicates removed: **{dq['exact_duplicate_rows_removed']}**.
  Conflicting duplicate `order_id` rows quarantined: **{dq['conflicting_duplicate_order_ids_quarantined']}**.
  Other invalid rows quarantined: **{dq['invalid_rows_quarantined']}**.
- Cleaned order rows used for analysis: **{dq['cleaned_order_rows']:,}**.
- Products: **{dq['products_total']}** across **{dq['product_categories']}** categories.
- Reviews: **{dq['reviews_total']:,}** total, **{dq['reviews_unique_ids']:,}** unique `review_id` values,
  **{dq['orphan_reviews']}** orphan reviews (reference an order absent from the cleaned orders table; retained for
  classification, excluded from product-level joins).

### Validation findings
{issue_lines}

## 2. Revenue after discounts

Two metrics are reported and must not be conflated:

- **Completed-order net revenue** (the realized-sales KPI; excludes Returned/Cancelled):
  gross **PKR {rev['completed_only']['gross_pkr']:,.0f}**, discount **PKR {rev['completed_only']['discount_pkr']:,.0f}**,
  net **PKR {rev['completed_only']['net_pkr']:,.0f}**, units **{rev['completed_only']['units']:,}**,
  average order value **PKR {rev['completed_only']['average_order_value_pkr']:,.2f}** over
  **{rev['completed_only']['order_count']:,}** orders.
- **All-status discounted order value** (includes Returned/Cancelled; does **not** represent cash actually collected
  or account for refund timing, which this dataset does not record): **PKR {rev['all_status']['net_pkr']:,.0f}**
  over **{rev['all_status']['order_count']:,}** orders.

### Order status breakdown
| Status | Orders | Units | Net value (PKR) |
|---|---:|---:|---:|
{status_lines}

### Top 5 products by completed net revenue
| # | Product | Net revenue (PKR) | Units |
|---|---|---:|---:|
{top_products_lines}

## 3. Customer review classification

- **{rv['total']:,}** reviews classified into five categories by a deterministic rule-based classifier (see
  `src/task1_classifier.py`); **{rv['needs_review_count']}** flagged `needs_review` (ambiguous: matched signals
  for more than one category).
- Category counts: {", ".join(f"{k} = {v}" for k, v in rv['category_counts'].items())}.

### Top 5 products by defect review rate
(defect review count / all reviews referencing that product x 100; zero-review products shown as 0.0%)

| Product | Defect reviews | Total reviews | Rate |
|---|---:|---:|---:|
{defect_lines}

## 4. Limitations (explicit, not inferred)

- The five review categories and the 25-distinct-statement classification are **author-defined rule outputs**, not
  an independently supplied ground-truth label set; no ML accuracy/generalization claim is made. See
  `docs/DATA_DICTIONARY.md` and `tests/test_classifier.py` for the regression fixture and its caveats.
- Revenue figures reflect **recorded order value after discount**, not confirmed cash collection, payment
  settlement, or refund timing - the dataset has no payment-ledger or refund-date fields.
- `examples.csv` and the original `README.txt` referenced by the starter kit were **not supplied** with this
  dataset; no substitute ground truth was fabricated (see `START_HERE.txt`, `AUDIT_BASELINE.json`).
- Defect review rate measures **complaint language frequency**, not an engineering-verified manufacturing defect
  rate; it must not be read as a product failure/return-rate statistic.
- No causal claims are made about *why* any product/city/month performs as it does - only the measured values are
  reported.

---
*This file is regenerated by `scripts/run_all.py` -> `src/eda_report.py` from the live dataset on every run. See
`outputs/analytics_summary.json` and `outputs/validation_report.json` for the full machine-readable figures.*
"""


def write_eda_report(analytics: dict) -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "EDA_REPORT.md"
    path.write_text(build_eda_report(analytics), encoding="utf-8")
    return str(path)

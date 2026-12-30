"""Canonical schema definitions for the three supplied CSVs.

These constants are the single source of truth for column names, allowed
enumerations and validation bounds used across the cleaning, analytics,
classification and API layers.
"""

from __future__ import annotations

ORDERS_COLUMNS = [
    "order_id",
    "order_date",
    "city",
    "product_id",
    "units",
    "discount_pct",
    "channel",
    "status",
]
PRODUCTS_COLUMNS = ["product_id", "product_name", "category", "price_pkr"]
REVIEWS_COLUMNS = ["review_id", "order_id", "review_text"]

ALLOWED_STATUSES = {"Completed", "Returned", "Cancelled"}
ALLOWED_CHANNELS = {"Online", "Store"}
ALLOWED_CITIES = {"Karachi", "Lahore", "Islamabad", "Multan", "Peshawar"}

# Statuses that count toward the primary "realized sales" revenue KPI.
# Returned/Cancelled orders did not result in retained sales and are excluded
# from the default KPI, but are still reported separately (see revenue.py).
REALIZED_SALES_STATUSES = {"Completed"}

MIN_UNITS = 1
MAX_UNITS = 1000  # generous sanity ceiling; real max in dataset is 5
MIN_DISCOUNT_PCT = 0
MAX_DISCOUNT_PCT = 100
MIN_PRICE_PKR = 0

REVIEW_CATEGORIES = [
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]

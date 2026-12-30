"""Headless chart generation. Six labelled, accessible charts covering the
rubric's required views: monthly revenue trend, top products, city revenue,
review category distribution, product defect rate (with counts/denominators),
and order status / gross-discount-net breakdown.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless/CI-safe before pyplot import

import matplotlib.pyplot as plt
import pandas as pd

from src.config import CHARTS_DIR, TABLES_DIR

ACCESSIBLE_PALETTE = [
    "#1b6ca8",
    "#d1495b",
    "#2a9d8f",
    "#e9a022",
    "#6a4c93",
    "#4c956c",
    "#8d99ae",
    "#c77dff",
]
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
    }
)


def _save(fig, name: str) -> str:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _save_table(df: pd.DataFrame, name: str) -> str:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / name
    df.to_csv(path, index=False)
    return str(path)


def chart_monthly_net_revenue(
    monthly: list[dict], date_min: str, date_max: str
) -> tuple[str, str]:
    df = pd.DataFrame(monthly).sort_values("month")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(
        df["month"], df["net_pkr"], marker="o", color=ACCESSIBLE_PALETTE[0], linewidth=2
    )
    ax.set_title(
        f"Monthly Net Revenue After Discounts, Completed Orders ({date_min} to {date_max})"
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Net Revenue (PKR)")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.grid(axis="y", alpha=0.3)
    for x, y in zip(df["month"], df["net_pkr"]):
        ax.annotate(
            f"{y:,.0f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    path = _save(fig, "01_monthly_net_revenue.png")
    tpath = _save_table(df[["month", "net_pkr"]], "monthly_net_revenue.csv")
    return path, tpath


def chart_top_products_revenue(by_product: list[dict]) -> tuple[str, str]:
    df = pd.DataFrame(by_product).sort_values("net_pkr", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(df["product_name"], df["net_pkr"], color=ACCESSIBLE_PALETTE[1])
    ax.set_title("Product Revenue After Discounts, Completed Orders (PKR)")
    ax.set_xlabel("Net Revenue (PKR)")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    for y, v in enumerate(df["net_pkr"]):
        ax.text(v, y, f" {v:,.0f}", va="center", fontsize=8)
    path = _save(fig, "02_top_products_revenue.png")
    tpath = _save_table(
        df.sort_values("net_pkr", ascending=False), "product_revenue.csv"
    )
    return path, tpath


def chart_city_revenue(by_city: list[dict]) -> tuple[str, str]:
    df = pd.DataFrame(by_city).sort_values("net_pkr", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(df["city"], df["net_pkr"], color=ACCESSIBLE_PALETTE[2])
    ax.set_title("City Revenue After Discounts, Completed Orders (PKR)")
    ax.set_ylabel("Net Revenue (PKR)")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    for x, v in enumerate(df["net_pkr"]):
        ax.text(x, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    path = _save(fig, "03_city_revenue.png")
    tpath = _save_table(df, "city_revenue.csv")
    return path, tpath


def chart_review_category_distribution(category_counts: dict) -> tuple[str, str]:
    df = pd.DataFrame(
        sorted(category_counts.items(), key=lambda kv: -kv[1]),
        columns=["category", "count"],
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(df["category"], df["count"], color=ACCESSIBLE_PALETTE[: len(df)])
    ax.set_title(
        f"Customer Review Classification Distribution (n={int(df['count'].sum())})"
    )
    ax.set_ylabel("Review Count")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    for x, v in enumerate(df["count"]):
        ax.text(x, v, str(v), ha="center", va="bottom", fontsize=9)
    path = _save(fig, "04_review_category_distribution.png")
    tpath = _save_table(df, "review_category_distribution.csv")
    return path, tpath


def chart_product_defect_rate(defect_rates: list[dict]) -> tuple[str, str]:
    df = pd.DataFrame(defect_rates).sort_values("rate_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(df["product_name"], df["rate_pct"], color=ACCESSIBLE_PALETTE[3])
    ax.set_title(
        "Product Defect Review Rate (defect reviews / all reviews for product x 100)"
    )
    ax.set_xlabel("Defect Rate (%)")
    for y, (rate, defect_n, total_n) in enumerate(
        zip(df["rate_pct"], df["defect_reviews"], df["total_reviews"])
    ):
        ax.text(
            rate, y, f" {rate:.1f}% ({defect_n}/{total_n})", va="center", fontsize=8
        )
    path = _save(fig, "05_product_defect_rate.png")
    tpath = _save_table(
        df.sort_values("rate_pct", ascending=False), "product_defect_rate.csv"
    )
    return path, tpath


def chart_status_breakdown(status_rows: list[dict]) -> tuple[str, str]:
    df = pd.DataFrame(status_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    axes[0].bar(df["status"], df["order_count"], color=ACCESSIBLE_PALETTE[4])
    axes[0].set_title("Order Count by Status")
    axes[0].set_ylabel("Orders")
    for x, v in enumerate(df["order_count"]):
        axes[0].text(x, v, str(v), ha="center", va="bottom", fontsize=9)

    width = 0.35
    x = range(len(df))
    axes[1].bar(
        [i - width / 2 for i in x],
        df["gross_pkr"],
        width,
        label="Gross",
        color=ACCESSIBLE_PALETTE[5],
    )
    axes[1].bar(
        [i + width / 2 for i in x],
        df["net_pkr"],
        width,
        label="Net (after discount)",
        color=ACCESSIBLE_PALETTE[6],
    )
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(df["status"])
    axes[1].set_title("Gross vs Net Discounted Value by Status (PKR)")
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axes[1].legend()

    path = _save(fig, "06_order_status_breakdown.png")
    tpath = _save_table(df, "order_status_breakdown.csv")
    return path, tpath


def generate_all_charts(analytics: dict) -> list[dict]:
    """analytics: dict produced by task1_analytics.run_pipeline()."""
    results = []
    p, t = chart_monthly_net_revenue(
        analytics["revenue"]["monthly_net_pkr"],
        analytics["date_range"]["min"],
        analytics["date_range"]["max"],
    )
    results.append({"chart": p, "table": t, "title": "Monthly net revenue"})
    p, t = chart_top_products_revenue(analytics["revenue"]["by_product"])
    results.append({"chart": p, "table": t, "title": "Top products by net revenue"})
    p, t = chart_city_revenue(analytics["revenue"]["by_city"])
    results.append({"chart": p, "table": t, "title": "City revenue"})
    p, t = chart_review_category_distribution(analytics["reviews"]["category_counts"])
    results.append({"chart": p, "table": t, "title": "Review category distribution"})
    p, t = chart_product_defect_rate(analytics["reviews"]["defect_rates"])
    results.append({"chart": p, "table": t, "title": "Product defect rate"})
    p, t = chart_status_breakdown(analytics["revenue"]["status_breakdown"])
    results.append({"chart": p, "table": t, "title": "Order status breakdown"})
    return results

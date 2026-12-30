import pytest

from src.data_validation import load_and_clean
from src.revenue import (
    compute_revenue,
    group_net_by,
    join_orders_products,
    revenue_summary,
    status_breakdown,
)


@pytest.fixture(scope="module")
def merged(real_data_root):
    orders, products, reviews, _ = load_and_clean(real_data_root)
    m = join_orders_products(orders, products)
    return compute_revenue(m)


def test_join_does_not_multiply_rows(real_data_root):
    orders, products, reviews, _ = load_and_clean(real_data_root)
    merged = join_orders_products(orders, products)
    assert len(merged) == len(orders)


def test_completed_revenue_matches_independent_audit(merged):
    s = revenue_summary(merged, realized_only=True)
    assert s["order_count"] == 4505
    assert s["units"] == 13422
    assert s["gross_pkr"] == pytest.approx(107_295_600, abs=1)
    assert s["discount_pkr"] == pytest.approx(10_787_240, abs=1)
    assert s["net_pkr"] == pytest.approx(96_508_360, abs=1)


def test_all_status_revenue_matches_independent_audit(merged):
    s = revenue_summary(merged, realized_only=False)
    assert s["net_pkr"] == pytest.approx(107_427_190, abs=1)


def test_gross_minus_discount_equals_net_for_every_row(merged):
    diffs = (merged["gross_pkr"] - merged["discount_pkr"] - merged["net_pkr"]).abs()
    assert (diffs < 1e-6).all()


def test_top_product_by_completed_net_revenue(merged):
    rows = group_net_by(merged, "product_name", realized_only=True)
    assert rows[0]["product_name"] == "Cooler"
    assert rows[0]["net_pkr"] == pytest.approx(24_508_150, abs=1)


def test_top_product_by_completed_units(merged):
    rows = group_net_by(merged, "product_name", realized_only=True)
    by_units = sorted(rows, key=lambda r: -r["units"])
    assert by_units[0]["product_name"] == "Keyboard"
    assert by_units[0]["units"] == 1172


def test_city_revenue_matches_independent_audit(merged):
    rows = {
        r["city"]: r["net_pkr"]
        for r in group_net_by(merged, "city", realized_only=True)
    }
    assert rows["Karachi"] == pytest.approx(20_130_195, abs=1)
    assert rows["Islamabad"] == pytest.approx(18_055_990, abs=1)


def test_status_breakdown_sums_to_all_orders(merged):
    rows = status_breakdown(merged)
    assert sum(r["order_count"] for r in rows) == 5000
    counts = {r["status"]: r["order_count"] for r in rows}
    assert counts == {"Completed": 4505, "Returned": 285, "Cancelled": 210}


def test_returned_and_cancelled_excluded_from_default_kpi(merged):
    completed_count = revenue_summary(merged, realized_only=True)["order_count"]
    all_count = revenue_summary(merged, realized_only=False)["order_count"]
    assert completed_count < all_count
    assert all_count == 5000

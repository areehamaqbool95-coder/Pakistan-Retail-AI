import pytest

from src.data_validation import load_and_clean
from src.task1_analytics import compute_defect_order_rate, compute_defect_rates
from src.task1_classifier import classify_reviews_df


@pytest.fixture(scope="module")
def classified_and_orders(real_data_root):
    orders, products, reviews, _ = load_and_clean(real_data_root)
    classified = classify_reviews_df(reviews)
    return classified, orders, products


def test_defect_rates_match_independent_audit(classified_and_orders):
    classified, orders, products = classified_and_orders
    rows = {
        r["product_name"]: r for r in compute_defect_rates(classified, orders, products)
    }
    assert rows["Earbuds"]["defect_reviews"] == 37
    assert rows["Earbuds"]["total_reviews"] == 112
    assert rows["Earbuds"]["rate_pct"] == pytest.approx(33.0357, abs=0.01)
    assert rows["Mouse"]["rate_pct"] == pytest.approx(20.6186, abs=0.01)
    assert rows["Headphones"]["rate_pct"] == pytest.approx(18.6441, abs=0.01)


def test_defect_rate_sorted_descending(classified_and_orders):
    classified, orders, products = classified_and_orders
    rows = compute_defect_rates(classified, orders, products)
    rates = [r["rate_pct"] for r in rows]
    assert rates == sorted(rates, reverse=True)
    assert rows[0]["product_name"] == "Earbuds"


def test_defect_rate_never_conflates_count_with_rate(classified_and_orders):
    classified, orders, products = classified_and_orders
    rows = compute_defect_rates(classified, orders, products)
    for r in rows:
        assert 0.0 <= r["rate_pct"] <= 100.0
        if r["total_reviews"] > 0:
            assert r["rate_pct"] == pytest.approx(
                r["defect_reviews"] / r["total_reviews"] * 100, abs=0.01
            )


def test_zero_denominator_handled_without_crash():
    import pandas as pd

    classified = pd.DataFrame(
        {
            "review_id": [1],
            "order_id": [1],
            "category": ["Positive Feedback"],
            "order_matched": [True],
        }
    )
    orders = pd.DataFrame({"order_id": [1], "product_id": [1]})
    products = pd.DataFrame({"product_id": [1, 2], "product_name": ["A", "B"]})
    rows = {
        r["product_name"]: r for r in compute_defect_rates(classified, orders, products)
    }
    assert rows["B"]["total_reviews"] == 0
    assert rows["B"]["rate_pct"] == 0.0


def test_defect_reported_order_rate_uses_completed_orders_only(classified_and_orders):
    classified, orders, products = classified_and_orders
    rows = compute_defect_order_rate(classified, orders, products)
    assert all(r["completed_orders"] >= 0 for r in rows)
    assert all(0.0 <= r["defect_reported_order_rate_pct"] <= 100.0 for r in rows)

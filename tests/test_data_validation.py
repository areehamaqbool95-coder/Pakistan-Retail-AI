from src.data_validation import load_and_clean


class TestRealDataset:
    def test_baseline_counts(self, real_data_root):
        orders, products, reviews, report = load_and_clean(real_data_root)
        assert report.raw_order_rows == 5015
        assert report.exact_duplicate_rows_removed == 15
        assert report.cleaned_order_rows == 5000
        assert report.conflicting_duplicate_order_ids_quarantined == 0
        assert report.invalid_rows_quarantined == 0
        assert report.status_counts == {
            "Completed": 4505,
            "Returned": 285,
            "Cancelled": 210,
        }
        assert report.products_total == 12
        assert report.product_categories == 4
        assert report.reviews_total == 1200
        assert report.reviews_unique_ids == 1200
        assert report.orphan_reviews == 0
        assert report.date_min == "2026-01-01"
        assert report.date_max == "2026-06-30"

    def test_order_ids_unique_after_cleaning(self, real_data_root):
        orders, *_ = load_and_clean(real_data_root)
        assert orders["order_id"].is_unique
        assert len(orders) == orders["order_id"].nunique()

    def test_all_product_ids_resolve(self, real_data_root):
        orders, products, *_ = load_and_clean(real_data_root)
        assert set(orders["product_id"]).issubset(set(products["product_id"]))

    def test_cities_within_allowed_set(self, real_data_root):
        from src.schemas import ALLOWED_CITIES

        orders, *_ = load_and_clean(real_data_root)
        assert set(orders["city"]).issubset(ALLOWED_CITIES)


class TestEdgeCaseFixture:
    """Exercises validation paths the clean real dataset never triggers:
    conflicting duplicate IDs, invalid units/discount/status/date, missing
    FK, and an unknown-city warning that must NOT cause quarantine."""

    def test_exact_duplicate_removed(self, edge_case_data_root):
        orders, products, reviews, report = load_and_clean(edge_case_data_root)
        assert report.raw_order_rows == 12
        assert report.exact_duplicate_rows_removed == 1

    def test_conflicting_duplicate_quarantined(self, edge_case_data_root):
        orders, products, reviews, report = load_and_clean(edge_case_data_root)
        assert report.conflicting_duplicate_order_ids_quarantined == 2
        assert 2 not in set(orders["order_id"])

    def test_invalid_rows_quarantined(self, edge_case_data_root):
        orders, products, reviews, report = load_and_clean(edge_case_data_root)
        assert report.invalid_rows_quarantined == 5
        remaining_ids = set(orders["order_id"])
        assert 3 not in remaining_ids  # negative units
        assert 4 not in remaining_ids  # unknown status
        assert 5 not in remaining_ids  # discount_pct > 100
        assert 7 not in remaining_ids  # missing product FK
        assert 8 not in remaining_ids  # unparseable date

    def test_unknown_city_kept_but_warned(self, edge_case_data_root):
        orders, products, reviews, report = load_and_clean(edge_case_data_root)
        assert 6 in set(orders["order_id"])  # NotACity kept
        codes = {i.code for i in report.issues}
        assert "unknown_city" in codes

    def test_quarantine_file_written(self, edge_case_data_root, tmp_path):
        # load_and_clean writes outputs/quarantined_orders.csv relative to
        # data_root.parent - verify it is produced with the expected rows.
        load_and_clean(edge_case_data_root)
        quarantine_path = (
            edge_case_data_root.parent / "outputs" / "quarantined_orders.csv"
        )
        assert quarantine_path.exists()
        import pandas as pd

        q = pd.read_csv(quarantine_path)
        assert len(q) == 7  # 2 conflicting + 5 invalid

    def test_cleaned_rows_final_count(self, edge_case_data_root):
        orders, products, reviews, report = load_and_clean(edge_case_data_root)
        assert report.cleaned_order_rows == 4
        assert set(orders["order_id"]) == {1, 6, 9, 10}

    def test_reviews_never_dropped_even_if_orphan(self, edge_case_data_root):
        orders, products, reviews, report = load_and_clean(edge_case_data_root)
        assert len(reviews) == 4  # all rows preserved
        assert report.orphan_reviews == 1  # review_id 3 -> order_id 9999
        orphan_row = reviews[reviews["review_id"] == 3].iloc[0]
        assert orphan_row["order_matched"] == False  # noqa: E712

    def test_missing_required_column_raises(self, tmp_path):
        import pandas as pd

        bad_root = tmp_path / "bad"
        bad_root.mkdir()
        pd.DataFrame({"order_id": [1], "order_date": ["2026-01-01"]}).to_csv(
            bad_root / "orders.csv", index=False
        )
        pd.DataFrame(
            {
                "product_id": [1],
                "product_name": ["X"],
                "category": ["Y"],
                "price_pkr": [1],
            }
        ).to_csv(bad_root / "products.csv", index=False)
        pd.DataFrame({"review_id": [1], "order_id": [1], "review_text": ["ok"]}).to_csv(
            bad_root / "reviews.csv", index=False
        )
        import pytest

        with pytest.raises(ValueError, match="missing required columns"):
            load_and_clean(bad_root)

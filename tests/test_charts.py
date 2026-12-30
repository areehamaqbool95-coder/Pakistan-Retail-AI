from src.charts import generate_all_charts


def test_six_charts_generated_with_real_content(real_pipeline):
    results = generate_all_charts(real_pipeline["analytics"])
    assert len(results) == 6
    for r in results:
        chart_path = r["chart"]
        table_path = r["table"]
        import os

        assert os.path.exists(chart_path)
        assert os.path.getsize(chart_path) > 5000  # not a blank/corrupt PNG
        assert os.path.exists(table_path)
        assert os.path.getsize(table_path) > 10


def test_classified_reviews_csv_has_no_duplicate_or_dropped_rows(real_pipeline):
    classified = real_pipeline["classified_reviews"]
    assert len(classified) == 1200
    assert classified["review_id"].nunique() == 1200

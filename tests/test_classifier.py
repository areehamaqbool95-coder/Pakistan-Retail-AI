import pandas as pd

from src.task1_classifier import classify_reviews_df, classify_text

# The 25 distinct review statements actually observed in reviews.csv, with
# author-assigned expected categories. This is an author-created regression
# fixture (see docs/DATA_DICTIONARY.md) - NOT independently supplied ground
# truth - and is treated as such: a semantic regression check, not a claim
# of ML accuracy.
KNOWN_STATEMENTS = [
    ("An accessory was missing.", "Order Fulfillment"),
    ("Delivery was postponed twice.", "Delivery"),
    ("Everything works perfectly.", "Positive Feedback"),
    ("Excellent product quality.", "Positive Feedback"),
    ("Great value for money.", "Positive Feedback"),
    ("I am very satisfied with my purchase.", "Positive Feedback"),
    ("I received a different colour.", "Order Fulfillment"),
    ("I received the wrong product.", "Order Fulfillment"),
    ("I was charged an additional fee.", "Billing"),
    ("I was charged twice.", "Billing"),
    ("I would definitely purchase again.", "Positive Feedback"),
    ("It overheats within minutes.", "Product Defect"),
    ("My discount was not applied.", "Billing"),
    ("My order arrived three days late.", "Delivery"),
    ("My refund is still pending.", "Billing"),
    ("Part of my order was missing.", "Order Fulfillment"),
    ("The box was empty.", "Order Fulfillment"),
    ("The casing cracked during normal use.", "Product Defect"),
    ("The courier never contacted me.", "Delivery"),
    ("The invoice amount is incorrect.", "Billing"),
    ("The parcel arrived at the wrong address.", "Delivery"),
    ("The power button is broken.", "Product Defect"),
    ("The product keeps switching off.", "Product Defect"),
    ("The product stopped working after two days.", "Product Defect"),
    ("Tracking stopped updating.", "Delivery"),
]

# Unseen paraphrases/negative examples authored independently of the 25
# statements above, to check the rules generalize rather than memorize.
UNSEEN_PARAPHRASES = [
    ("The earbuds stopped working after a week.", "Product Defect"),
    ("My laptop charger is faulty and sparks.", "Product Defect"),
    ("The device overheated and shut down.", "Product Defect"),
    ("My package never arrived and the courier ignored my calls.", "Delivery"),
    ("The rider was two days late.", "Delivery"),
    ("I got billed twice for the same order.", "Billing"),
    ("There was a hidden fee on my invoice.", "Billing"),
    ("I received someone else's order instead of mine.", "Order Fulfillment"),
    ("The box arrived with an accessory missing.", "Order Fulfillment"),
    ("Absolutely love this, will buy again!", "Positive Feedback"),
    ("Fantastic quality and great value for money.", "Positive Feedback"),
    (
        "I am not satisfied with this purchase.",
        None,
    ),  # negated positive - must NOT be Positive Feedback
    ("This product is not great at all.", None),
]

AMBIGUOUS_UNMATCHED = [
    "asdkjaslkdj qweqwe random text",
    "",
]


def test_all_25_known_statements_classified_as_expected():
    for text, expected in KNOWN_STATEMENTS:
        result = classify_text(text)
        assert (
            result.category == expected
        ), f"{text!r} -> {result.category}, expected {expected}"
        assert result.needs_review is False


def test_classifier_covers_all_five_categories():
    categories = {expected for _, expected in KNOWN_STATEMENTS}
    from src.schemas import REVIEW_CATEGORIES

    assert categories == set(REVIEW_CATEGORIES)


def test_unseen_paraphrases_generalize():
    for text, expected in UNSEEN_PARAPHRASES:
        result = classify_text(text)
        if expected is not None:
            assert (
                result.category == expected
            ), f"{text!r} -> {result.category}, expected {expected}"


def test_negated_positive_sentiment_is_not_flagged_positive():
    for text, expected in UNSEEN_PARAPHRASES:
        if expected is None:
            result = classify_text(text)
            assert (
                result.category != "Positive Feedback"
            ), f"{text!r} incorrectly classified as Positive Feedback"


def test_disambiguates_wrong_address_vs_wrong_item():
    assert (
        classify_text("The parcel arrived at the wrong address.").category == "Delivery"
    )
    assert (
        classify_text("I received the wrong item in my order.").category
        == "Order Fulfillment"
    )


def test_disambiguates_stopped_tracking_vs_stopped_working():
    assert (
        classify_text("Tracking stopped updating for my order.").category == "Delivery"
    )
    assert (
        classify_text("The blender stopped working completely.").category
        == "Product Defect"
    )


def test_unmatched_text_flagged_needs_review():
    for text in AMBIGUOUS_UNMATCHED:
        result = classify_text(text)
        assert result.needs_review is True
        assert result.method == "unmatched_fallback"
        assert result.category in {
            "Delivery",
            "Product Defect",
            "Billing",
            "Order Fulfillment",
            "Positive Feedback",
        }


def test_ambiguous_multi_category_flags_needs_review():
    # mentions both a defect ("broken") and a billing signal ("refund")
    result = classify_text("It arrived broken and now my refund is pending.")
    assert result.needs_review is True
    assert len(result.candidate_categories) > 1


def test_classify_reviews_df_preserves_row_count_and_adds_columns():
    df = pd.DataFrame(
        {
            "review_id": [1, 2, 3],
            "order_id": [10, 11, 12],
            "review_text": [
                "Great product!",
                "It broke after a day.",
                "Charged twice.",
            ],
        }
    )
    out = classify_reviews_df(df)
    assert len(out) == 3
    assert set(
        ["category", "needs_review", "confidence_level", "classification_method"]
    ).issubset(out.columns)


def test_aggregate_counts_match_independent_audit_on_real_corpus(real_data_root):
    import pandas as pd

    reviews = pd.read_csv(real_data_root / "reviews.csv")
    out = classify_reviews_df(reviews)
    counts = out["category"].value_counts().to_dict()
    assert counts == {
        "Positive Feedback": 639,
        "Delivery": 190,
        "Product Defect": 184,
        "Billing": 102,
        "Order Fulfillment": 85,
    }

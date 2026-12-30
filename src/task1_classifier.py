"""Deterministic, rule-based review classifier (no ML training, no API key).

Design notes (see CLAUDE_CODE_MASTER_PROMPT.md section 2):
  - General phrase/regex rules, not a lookup table keyed on the 25 observed
    review strings. The 25 strings happen to be covered because the rules
    are written to cover their underlying phenomena (and plausible
    paraphrases of them), not because the strings are special-cased.
  - Explicit disambiguation for overlapping surface forms the prompt calls
    out by name: "wrong address" (Delivery) vs "wrong item/product/colour"
    (Order Fulfillment); "stopped tracking/tracking stopped updating"
    (Delivery) vs "stopped working" (Product Defect).
  - Negation-aware positive-sentiment matching ("not satisfied" must not
    count as Positive Feedback).
  - Every input receives one of the five mandated categories, but outputs
    also carry `needs_review` + `confidence_level` + `matched_rules` so a
    low-signal / ambiguous / totally novel input is visibly tentative
    rather than silently miscategorized with fake confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.schemas import REVIEW_CATEGORIES

NEGATION_RE = re.compile(
    r"\b(not|never|n't|no|without|isn't|wasn't|doesn't|didn't|hasn't|haven't|hardly|barely|none)\b"
)


def _normalize(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s'%]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


@dataclass
class Rule:
    pattern: re.Pattern
    label: str  # short machine-readable signal name


# Ordered by category priority when multiple categories match in the same
# review: Product Defect and Billing are treated as most business-critical,
# then Delivery, then general Order Fulfillment, with Positive Feedback only
# considered when nothing negative/operational matched.
CATEGORY_RULES: dict[str, list[Rule]] = {
    "Product Defect": [
        Rule(re.compile(r"\bstopped working\b"), "stopped_working"),
        Rule(re.compile(r"\bstopped functioning\b"), "stopped_functioning"),
        Rule(re.compile(r"\b(?:does not|doesn't|does not) work\b"), "does_not_work"),
        Rule(re.compile(r"\bnot working\b"), "not_working"),
        Rule(re.compile(r"\bbroken\b"), "broken"),
        Rule(re.compile(r"\bcrack(?:ed|s|ing)?\b"), "cracked"),
        Rule(re.compile(r"\bfault(?:y|ed|ily)?\b"), "faulty"),
        Rule(re.compile(r"\bdefect(?:ive)?\b"), "defective"),
        Rule(re.compile(r"\boverheat(?:s|ing|ed)?\b"), "overheats"),
        Rule(re.compile(r"\bdead on arrival\b"), "dead_on_arrival"),
        Rule(re.compile(r"\bswitch(?:es|ing|ed)? off\b"), "switches_off"),
        Rule(
            re.compile(r"\bturns? off (?:by itself|on its own|randomly)\b"),
            "turns_off_randomly",
        ),
        Rule(re.compile(r"\bmalfunction(?:s|ing|ed)?\b"), "malfunction"),
        Rule(re.compile(r"\bstopped charging\b"), "stopped_charging"),
        Rule(
            re.compile(r"\bbattery (?:drain(?:s|ed|ing)?|dies|died)\b"), "battery_issue"
        ),
        Rule(re.compile(r"\bno sound\b"), "no_sound"),
        Rule(re.compile(r"\bshort circuit(?:s|ed|ing)?\b"), "short_circuit"),
        Rule(re.compile(r"\bburn(?:t|ing|s)? smell\b"), "burn_smell"),
        Rule(re.compile(r"\bpoor (?:build )?quality\b"), "poor_quality"),
    ],
    "Billing": [
        Rule(re.compile(r"\bcharged twice\b"), "charged_twice"),
        Rule(re.compile(r"\bbilled twice\b"), "billed_twice"),
        Rule(re.compile(r"\bdouble charg(?:e|ed|ing)\b"), "double_charged"),
        Rule(re.compile(r"\bdouble bill(?:ed|ing)?\b"), "double_billed"),
        Rule(re.compile(r"\bduplicate charge\b"), "duplicate_charge"),
        Rule(re.compile(r"\badditional fee\b"), "additional_fee"),
        Rule(re.compile(r"\bextra (?:fee|charge)s?\b"), "extra_fee"),
        Rule(re.compile(r"\bhidden (?:fee|charge)s?\b"), "hidden_fee"),
        Rule(re.compile(r"\brefund\b"), "refund_mentioned"),
        Rule(
            re.compile(r"\bdiscount (?:was |is )?not applied\b"), "discount_not_applied"
        ),
        Rule(
            re.compile(
                r"\bpromo(?:tion)? code (?:not applied|didn't work|invalid|rejected)\b"
            ),
            "promo_failed",
        ),
        Rule(re.compile(r"\binvoice\b"), "invoice_mentioned"),
        Rule(re.compile(r"\bbilling (?:error|issue|mistake)\b"), "billing_error"),
        Rule(re.compile(r"\boverbilled|overcharged\b"), "overcharged"),
        Rule(
            re.compile(r"\bpayment (?:failed|issue|error|declined)\b"), "payment_issue"
        ),
        Rule(re.compile(r"\bwrong amount (?:charged|billed)\b"), "wrong_amount"),
    ],
    "Delivery": [
        Rule(
            re.compile(
                r"\btracking (?:stopped|has stopped|not updating|no longer updating)\b"
            ),
            "tracking_stopped",
        ),
        Rule(re.compile(r"\bstopped tracking\b"), "stopped_tracking"),
        Rule(re.compile(r"\btracking\b.*\b(stop|updat)"), "tracking_generic"),
        Rule(re.compile(r"\bwrong address\b"), "wrong_address"),
        Rule(re.compile(r"\bincorrect address\b"), "incorrect_address"),
        Rule(re.compile(r"\bdelivered to (?:the )?wrong\b"), "delivered_wrong_place"),
        Rule(re.compile(r"\bpostponed\b"), "postponed"),
        Rule(re.compile(r"\bdelay(?:ed|s|ing)?\b"), "delayed"),
        Rule(re.compile(r"\barrived .*\blate\b|\blate\b.*\barriv"), "arrived_late"),
        Rule(re.compile(r"\bcourier\b"), "courier_mentioned"),
        Rule(re.compile(r"\brider\b"), "rider_mentioned"),
        Rule(
            re.compile(r"\bnever (?:arrived|contacted|showed up|delivered)\b"),
            "never_arrived",
        ),
        Rule(
            re.compile(r"\b(?:did not|didn't) (?:arrive|show up)\b"), "did_not_arrive"
        ),
        Rule(re.compile(r"\bshipping delay\b"), "shipping_delay"),
        Rule(re.compile(r"\blost (?:in transit|package|parcel)\b"), "lost_in_transit"),
    ],
    "Order Fulfillment": [
        Rule(re.compile(r"\bwrong (?:item|product|size)\b"), "wrong_item"),
        Rule(re.compile(r"\breceived the wrong\b"), "received_wrong"),
        Rule(re.compile(r"\bdifferent colou?r\b"), "different_colour"),
        Rule(re.compile(r"\bwrong colou?r\b"), "wrong_colour"),
        Rule(
            re.compile(
                r"\b(?:accessory|accessories|part|parts|item|items) (?:was|were|is|are)? ?missing\b"
            ),
            "missing_component",
        ),
        Rule(
            re.compile(r"\bmissing (?:accessory|accessories|parts?|items?)\b"),
            "missing_component_2",
        ),
        Rule(re.compile(r"\bpart of my order\b"), "partial_order_missing"),
        Rule(re.compile(r"\bempty box\b"), "empty_box"),
        Rule(re.compile(r"\bbox (?:was |is )?empty\b"), "box_empty"),
        Rule(re.compile(r"\bincomplete order\b"), "incomplete_order"),
        Rule(re.compile(r"\bout of stock\b"), "out_of_stock"),
        Rule(re.compile(r"\bcancel(?:led|ed)\b"), "cancelled"),
        Rule(re.compile(r"\bwrong packaging\b"), "wrong_packaging"),
    ],
    "Positive Feedback": [
        Rule(re.compile(r"\bworks? perfectly\b"), "works_perfectly"),
        Rule(re.compile(r"\bexcellent\b"), "excellent"),
        Rule(re.compile(r"\bamazing\b"), "amazing"),
        Rule(re.compile(r"\bawesome\b"), "awesome"),
        Rule(re.compile(r"\bgreat\b"), "great"),
        Rule(re.compile(r"\bgood quality\b"), "good_quality"),
        Rule(re.compile(r"\bbest\b"), "best"),
        Rule(re.compile(r"\blove(?:d|s)?\b"), "love"),
        Rule(re.compile(r"\bsatisfied\b"), "satisfied"),
        Rule(re.compile(r"\bhappy\b"), "happy"),
        Rule(re.compile(r"\bpleased\b"), "pleased"),
        Rule(re.compile(r"\brecommend\b"), "recommend"),
        Rule(re.compile(r"\bvalue for money\b"), "value_for_money"),
        Rule(re.compile(r"\bpurchase again\b|\bbuy again\b"), "repeat_purchase"),
        Rule(re.compile(r"\bhigh quality\b"), "high_quality"),
    ],
}

PRIORITY_ORDER = [
    "Product Defect",
    "Billing",
    "Delivery",
    "Order Fulfillment",
    "Positive Feedback",
]


@dataclass
class ClassificationResult:
    category: str
    needs_review: bool
    confidence_level: str  # "high" | "medium" | "low"
    method: str  # "rule_match" | "negation_adjusted" | "unmatched_fallback"
    matched_rules: list[str] = field(default_factory=list)
    candidate_categories: list[str] = field(default_factory=list)
    rationale: str = ""


def classify_text(text: str) -> ClassificationResult:
    norm = _normalize(text)
    hits: dict[str, list[str]] = {cat: [] for cat in REVIEW_CATEGORIES}

    for category, rules in CATEGORY_RULES.items():
        for rule in rules:
            m = rule.pattern.search(norm)
            if not m:
                continue
            if category == "Positive Feedback":
                window_start = max(0, m.start() - 20)
                preceding = norm[window_start : m.start()]
                if NEGATION_RE.search(preceding):
                    continue  # negated positive sentiment: do not count
            hits[category].append(rule.label)

    matched_categories = [c for c in PRIORITY_ORDER if hits[c]]

    if not matched_categories:
        return ClassificationResult(
            category="Order Fulfillment",
            needs_review=True,
            confidence_level="low",
            method="unmatched_fallback",
            matched_rules=[],
            candidate_categories=[],
            rationale="No rule pattern matched this text; defaulted to Order Fulfillment as a neutral operational bucket pending human review.",
        )

    primary = matched_categories[0]
    ambiguous = len(matched_categories) > 1

    confidence = (
        "high"
        if len(hits[primary]) >= 2 and len(matched_categories) == 1
        else ("medium" if len(matched_categories) == 1 else "low")
    )

    return ClassificationResult(
        category=primary,
        needs_review=ambiguous,
        confidence_level=confidence,
        method="rule_match",
        matched_rules=hits[primary],
        candidate_categories=matched_categories,
        rationale=(
            f"Matched {primary} signal(s): {', '.join(hits[primary])}."
            + (
                f" Also matched: {', '.join(c for c in matched_categories if c != primary)} - flagged for human review."
                if ambiguous
                else ""
            )
        ),
    )


def classify_reviews_df(
    reviews_df: pd.DataFrame, text_col: str = "review_text"
) -> pd.DataFrame:
    out = reviews_df.copy()
    categories, needs_review, confidence, method, matched, candidates, rationale = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for text in out[text_col]:
        r = classify_text(text)
        categories.append(r.category)
        needs_review.append(r.needs_review)
        confidence.append(r.confidence_level)
        method.append(r.method)
        matched.append(";".join(r.matched_rules))
        candidates.append(";".join(r.candidate_categories))
        rationale.append(r.rationale)
    out["category"] = categories
    out["needs_review"] = needs_review
    out["confidence_level"] = confidence
    out["classification_method"] = method
    out["matched_rules"] = matched
    out["candidate_categories"] = candidates
    out["classification_reason"] = rationale
    return out


def run_classification(reviews_df: pd.DataFrame) -> pd.DataFrame:
    return classify_reviews_df(reviews_df)

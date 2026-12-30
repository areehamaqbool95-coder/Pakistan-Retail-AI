"""Rule-based intent/entity extraction for the Manager Agent. Reliable
keyword rules (deliberately overlapping where a real query needs more than
one agent - e.g. "investigate" implies both analytics and classification)
plus light entity extraction for product/city/month/status mentions, so the
Manager can delegate narrowly instead of always fanning out to everyone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.schemas import ALLOWED_CITIES, ALLOWED_STATUSES, REVIEW_CATEGORIES

PRODUCT_NAMES = [
    "Fan",
    "Cooler",
    "Blender",
    "Kettle",
    "Air Fryer",
    "Speaker",
    "Earbuds",
    "Headphones",
    "Lamp",
    "Mouse",
    "Keyboard",
    "Webcam",
]
PRODUCT_CATEGORIES = ["Cooling", "Kitchen", "Audio", "Office"]
MONTH_NAMES = {
    "january": "01",
    "february": "02",
    "march": "03",
    "april": "04",
    "may": "05",
    "june": "06",
    "july": "07",
    "august": "08",
    "september": "09",
    "october": "10",
    "november": "11",
    "december": "12",
}

# NOTE: every stem below ends in \w* rather than a bare \b - "investigat\b"
# would NOT match "investigate" (no word-boundary between "t" and "e"), and
# the same false-negative bites "polic[y|ies]", "complaint[s]",
# "deliver[y]", "warrant[y]", "fulfil[lment]", etc. \w* is required for the
# trailing \b to land in the right place for all inflected forms.
ANALYTICS_TRIGGERS = re.compile(
    r"\b(revenues?|sales|units? sold|most units|top[- ]?sell\w*|best[- ]?sell\w*|worst[- ]?sell\w*|"
    r"highest|lowest|average order value|aov|investigat\w*|priorit\w*|ranking\w*|how much)\b",
    re.I,
)
CLASSIFICATION_TRIGGERS = re.compile(
    r"\b(defect\w*|complaint\w*|review categor\w*|categor\w* distribution|investigat\w*|priorit\w*|classify\w*)\b",
    re.I,
)
KNOWLEDGE_TRIGGERS = re.compile(
    r"\b(polic\w*|refund\w*|return\w*|warrant\w*|replace\w*|repair\w*|deliver\w*|ship\w*|courier\w*|"
    r"bill\w*|charg\w*|invoice\w*|fulfil\w*|earbuds?.{0,20}days?|days?.{0,20}earbuds?)\b",
    re.I,
)
RECOMMENDATION_TRIGGERS = re.compile(
    r"\b(recommend\w*|improve\w*|improvement\w*|suggest\w*|action plan|what should|investigat\w*|priorit\w*)\b",
    re.I,
)

CLASSIFY_TEXT_RE = re.compile(
    r"classify (?:this|the following)?\s*review[:\-]?\s*(.+)", re.I
)


@dataclass
class ExtractedEntities:
    product_name: str | None = None
    city: str | None = None
    status: str | None = None
    product_category: str | None = None
    review_category: str | None = None
    month: str | None = (
        None  # "YYYY-MM" style suffix, e.g. "03" meaning any year present in data
    )
    day_count: int | None = None
    unmatched_city_mention: str | None = None
    unmatched_product_mention: str | None = None
    classify_text: str | None = None


@dataclass
class IntentResult:
    agents: list[str] = field(default_factory=list)
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    is_unknown: bool = False


def extract_entities(query: str) -> ExtractedEntities:
    e = ExtractedEntities()
    q = query

    for name in PRODUCT_NAMES:
        if re.search(rf"\b{re.escape(name)}s?\b", q, re.I):
            e.product_name = name
            break

    for city in ALLOWED_CITIES:
        if re.search(rf"\b{re.escape(city)}\b", q, re.I):
            e.city = city
            break

    for status in ALLOWED_STATUSES:
        if re.search(rf"\b{re.escape(status)}\b", q, re.I):
            e.status = status
            break

    for cat in PRODUCT_CATEGORIES:
        if re.search(rf"\b{re.escape(cat)}\b", q, re.I):
            e.product_category = cat
            break

    for cat in REVIEW_CATEGORIES:
        if cat.lower() in q.lower():
            e.review_category = cat
            break

    for name, num in MONTH_NAMES.items():
        if re.search(rf"\b{name}\b", q, re.I):
            e.month = num
            break
    m = re.search(r"\b2026-(\d{2})\b", q)
    if m:
        e.month = m.group(1)

    m = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*-?\s*days?\b",
        q,
        re.I,
    )
    if m:
        from src.policy_reasoner import _to_number

        e.day_count = _to_number(m.group(1))

    STOPWORDS = {
        "the",
        "this",
        "that",
        "management",
        "customers",
        "company",
        "which",
        "what",
        "first",
        "management",
        "product",
        "products",
        "march",
        "june",
        "january",
        "february",
        "april",
        "may",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
    if not e.city and not e.unmatched_product_mention:
        m = re.search(
            r"\b(?:in|for|at)\s+(?:the\s+)?([A-Z][a-zA-Z]+)\b(?!\s+product)", q
        )
        if m:
            candidate = m.group(1)
            if (
                candidate not in PRODUCT_NAMES
                and candidate.lower() not in STOPWORDS
                and candidate not in ALLOWED_CITIES
                and candidate not in PRODUCT_CATEGORIES
                and candidate not in REVIEW_CATEGORIES
            ):
                e.unmatched_city_mention = candidate

    if not e.product_name:
        m = re.search(r"\b(?:for|of)\s+(?:the\s+)?([A-Z][a-zA-Z]+)\s+product\b", q)
        if m and m.group(1) not in ALLOWED_CITIES:
            e.unmatched_product_mention = m.group(1)

    classify_match = CLASSIFY_TEXT_RE.search(q)
    if classify_match:
        e.classify_text = classify_match.group(1).strip().strip('"').strip("'")

    return e


def detect_intent(query: str) -> IntentResult:
    entities = extract_entities(query)
    agents: list[str] = []

    if entities.classify_text:
        return IntentResult(
            agents=["Classification Agent"], entities=entities, is_unknown=False
        )

    if ANALYTICS_TRIGGERS.search(query):
        agents.append("Data Analyst Agent")
    if CLASSIFICATION_TRIGGERS.search(query):
        agents.append("Classification Agent")
    if KNOWLEDGE_TRIGGERS.search(query):
        agents.append("Knowledge Agent")
    if RECOMMENDATION_TRIGGERS.search(query):
        agents.append("Recommendation Agent")

    is_unknown = len(agents) == 0
    return IntentResult(agents=agents, entities=entities, is_unknown=is_unknown)

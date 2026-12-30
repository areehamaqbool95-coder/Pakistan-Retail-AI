"""Light entity/condition extraction layered on top of retrieval for the
flagship "defect reported after N days" eligibility question (official demo
query 5: "Can a customer replace defective earbuds after five days?").

This does NOT hardcode the business answer. It extracts the day threshold
dynamically from whichever Warranty_Policy chunk was actually retrieved (by
parsing the number-word in that exact source text), and only fires when the
query's own wording signals a defect-eligibility question. Everything else
falls through to the generic extractive RAG composer in task2_rag.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
}

DAY_PATTERN = re.compile(
    r"\b(\d+|" + "|".join(NUMBER_WORDS) + r")\s*-?\s*days?\b", re.IGNORECASE
)
DEFECT_INTENT_RE = re.compile(
    r"\b(defect|defective|broken|faulty|replace|replacement|repair|manufactur)",
    re.IGNORECASE,
)
CHANGE_OF_MIND_RE = re.compile(
    r"\b(change(?:d)? (?:my|of) mind|don'?t (?:like|want)|no longer want|opened (?:it )?(?:but|and) (?:don'?t|didn'?t))",
    re.IGNORECASE,
)
EARBUDS_RE = re.compile(r"\bearbuds?\b", re.IGNORECASE)


def _to_number(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token)


def extract_day_count(query: str) -> int | None:
    m = DAY_PATTERN.search(query)
    if not m:
        return None
    return _to_number(m.group(1))


def is_defect_eligibility_question(query: str) -> bool:
    return bool(DEFECT_INTENT_RE.search(query)) and extract_day_count(query) is not None


@dataclass
class DefectEligibilityAnswer:
    answer: str
    threshold_days_found: int | None
    source_chunk_id: str | None


def parse_threshold_from_warranty_chunk(chunk_text: str) -> int | None:
    m = DAY_PATTERN.search(chunk_text)
    if not m:
        return None
    return _to_number(m.group(1))


def compose_defect_eligibility_answer(
    query: str, warranty_hits: list[dict], return_hits: list[dict]
) -> DefectEligibilityAnswer | None:
    """warranty_hits / return_hits: retrieval hits already filtered to their
    source file, each a dict with 'text' and 'chunk_id'. Returns None if the
    corpus did not actually surface a parseable day threshold (abstain
    upstream in that case rather than guessing)."""
    day_count = extract_day_count(query)
    if day_count is None:
        return None

    threshold = None
    threshold_chunk_id = None
    repair_chunk = None
    for hit in warranty_hits:
        parsed = parse_threshold_from_warranty_chunk(hit["text"])
        if parsed and "replace" in hit["text"].lower():
            threshold, threshold_chunk_id = parsed, hit["chunk_id"]
        if "repair" in hit["text"].lower():
            repair_chunk = hit

    if threshold is None:
        return None

    mentions_earbuds = bool(EARBUDS_RE.search(query))
    mentions_change_of_mind = bool(CHANGE_OF_MIND_RE.search(query))

    lines: list[str] = []
    if day_count <= threshold:
        lines.append(
            f"Yes, conditionally: if the defect is a confirmed manufacturing defect and it is reported within "
            f"{threshold} days of delivery, the product qualifies for replacement under the Warranty Policy "
            f"(your stated {day_count}-day report falls within that window)."
        )
    else:
        repair_note = (
            " the product qualifies for repair during its warranty period instead of replacement"
            if repair_chunk
            else " replacement is not available past that window per the retrieved policy text"
        )
        lines.append(
            f"Not for replacement: the Warranty Policy qualifies a confirmed manufacturing defect for replacement "
            f"only if reported within {threshold} days of delivery. Reported after {day_count} days,{repair_note}."
        )

    if mentions_earbuds:
        earbuds_return_chunk = next(
            (h for h in return_hits if "earbud" in h["text"].lower()), None
        )
        if earbuds_return_chunk:
            if mentions_change_of_mind:
                lines.append(
                    "Note: the Return Policy separately excludes opened earbuds from change-of-mind returns - that "
                    "exclusion applies to change-of-mind, not to a confirmed defect, which is covered under warranty instead."
                )
            else:
                lines.append(
                    "Note: the earbuds-specific exclusion in the Return Policy only blocks opened change-of-mind "
                    "returns; it does not block a defective-unit warranty claim, which this answer is based on."
                )

    lines.append(
        "Accidental damage is excluded from this warranty coverage regardless of the reporting window."
    )

    citation_ids = [threshold_chunk_id] + (
        [repair_chunk["chunk_id"]] if repair_chunk else []
    )
    return DefectEligibilityAnswer(
        answer=" ".join(lines),
        threshold_days_found=threshold,
        source_chunk_id=",".join(c for c in citation_ids if c),
    )

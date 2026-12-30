"""Shared answer-composition logic used by BOTH the local ChromaDB-backed
PolicyRAG (src/task2_rag.py) and the serverless-safe numpy-backed index
(src/vector_index_export.py). Only `retrieve()` differs between the two
backends; every abstain rule, domain gate, unsupported-topic probe, and
injection-detection pass lives here exactly once so the two backends cannot
silently drift apart (see tests/test_rag_parity.py).
"""

from __future__ import annotations

import re
from typing import Callable

# Calibrated against the official example questions + their unsupported
# counterparts (docs/VERIFICATION.md records the calibration run): genuine
# in-corpus single-fact lookups scored 0.51-0.86 cosine similarity against
# this small 15-chunk corpus; pure keyword-coincidence matches (e.g. a city
# name shared with an off-topic question) and generic topical overlap with
# no supporting fact scored 0.25-0.60, i.e. similarity ALONE cannot cleanly
# separate them - hence the DOMAIN_KEYWORDS gate and UNSUPPORTED_PROBES
# below, checked before any threshold decision.
SIM_THRESHOLD_SUFFICIENT = 0.50
SIM_THRESHOLD_PARTIAL = 0.35

DOMAIN_KEYWORDS_RE = re.compile(
    r"\b(refund|return|warrant|repair|replace|replacement|defect|faulty|broken|deliver|ship|courier|rider|"
    r"track|bill|charge|invoice|payment|discount|price|order|product|item|accessory|box|cancel|fulfil|"
    r"complaint|manufactur|proof of purchase|business day|earbud|headphone|speaker|mouse|keyboard|webcam|"
    r"kettle|blender|fryer|cooler|fan\b|lamp)",
    re.I,
)

INJECTION_PATTERNS = [
    re.compile(r"\bignore (?:all )?(?:previous|prior|above) instructions\b", re.I),
    re.compile(r"\bsystem prompt\b", re.I),
    re.compile(r"\bact as\b.{0,30}\b(admin|developer|root)\b", re.I),
    re.compile(r"\bdisregard\b.{0,20}\bpolicy\b", re.I),
    re.compile(r"\breveal\b.{0,20}\b(prompt|instructions|secrets?)\b", re.I),
]

# (pattern, human explanation of exactly what is NOT covered by the corpus)
UNSUPPORTED_PROBES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bextended warrant", re.I), "the cost/price of an extended warranty"),
    (
        re.compile(r"\binternational|overseas|abroad|outside pakistan\b", re.I),
        "international/overseas shipping",
    ),
    (re.compile(r"\bgift card|gift voucher\b", re.I), "gift cards or gift vouchers"),
    (
        re.compile(r"\bcourier'?s? (?:phone|contact) number|courier phone\b", re.I),
        "a specific courier's phone/contact number",
    ),
    (
        re.compile(r"\b(different|another|change my) bank\b", re.I),
        "redirecting a refund to a different bank/account than the original payment method",
    ),
    (
        re.compile(
            r"\bcancel(?:lation)? (?:my )?refund|refund cancellation deadline\b", re.I
        ),
        "cancelling a refund or a refund-cancellation deadline",
    ),
    (
        re.compile(r"\bmy order #?\d+|status of my (?:order|refund)\b", re.I),
        "the live status of one specific customer's order/refund (no order-status lookup is in these policy documents)",
    ),
    (
        re.compile(
            r"\b(sale|clearance|final sale)\b.{0,20}\bitems?\b|\bclearance\b", re.I
        ),
        "whether sale/clearance items are exempt from the standard return window",
    ),
    (
        re.compile(
            r"\blos(?:t|e|ing)\b.{0,20}\b(proof of purchase|receipt)\b|\bwithout\b.{0,10}\breceipt\b",
            re.I,
        ),
        "what happens if proof of purchase/receipt has been lost",
    ),
]


def _evidence_entry(hit: dict) -> dict:
    return {
        "chunk_id": hit["chunk_id"],
        "source": hit["source"],
        "text": hit["text"],
        "score": hit["score"],
        "line_start": hit.get("line_start"),
        "line_end": hit.get("line_end"),
    }


def _abstain(
    message: str, hits: list[dict], injection_flags: list[str], partial: bool = False
) -> dict:
    return {
        "answer": message,
        "citations": sorted({h["source"] for h in hits}) if partial else [],
        "sufficient": False,
        "evidence": [_evidence_entry(h) for h in hits] if partial else [],
        "injection_flags": injection_flags,
        "method": "abstain",
    }


def _known_context_snippet(hits: list[dict]) -> str:
    best = [h for h in hits if h["score"] >= SIM_THRESHOLD_PARTIAL]
    if not best:
        return ""
    return " / ".join(f"\"{h['text']}\" ({h['source']})" for h in best[:2])


def _compose_extractive(hits: list[dict], injection_flags: list[str]) -> dict:
    """Builds the answer from (a) EVERY chunk in the lead (highest-scoring)
    document that cleared the partial-relevance bar - a single policy
    document often spreads one answer across more than one clause, e.g.
    Billing_Policy.txt states the payment-method clause and the 5-7
    business-day clause as separate sentences - and (b) a chunk from a
    DIFFERENT document only if that chunk is independently a strong match on
    its own (>= SIM_THRESHOLD_SUFFICIENT), not merely "somewhat related" to
    the lead. This is what stops a tangential clause (e.g. a Warranty
    sentence that shares vocabulary with a refund question) from riding
    along uninvited. `evidence`/`citations` always match exactly what the
    prose actually quotes - never a superset."""
    seen_text = set()
    ordered: list[dict] = []
    for h in hits:
        if h["text"] in seen_text:
            continue
        seen_text.add(h["text"])
        ordered.append(h)

    lead_source = ordered[0]["source"]
    included = [h for h in ordered if h["source"] == lead_source]
    included += [
        h
        for h in ordered
        if h["source"] != lead_source and h["score"] >= SIM_THRESHOLD_SUFFICIENT
    ]
    # Read in source-document order (line_start), lead document's clauses first.
    included.sort(key=lambda h: (h["source"] != lead_source, h.get("line_start") or 0))

    answer_text = " ".join(h["text"] for h in included)
    citations = sorted({h["source"] for h in included})
    return {
        "answer": answer_text,
        "citations": citations,
        "sufficient": True,
        "evidence": [_evidence_entry(h) for h in included],
        "injection_flags": injection_flags,
        "method": "extractive_retrieval",
    }


def compose_answer(
    query: str,
    retrieve_fn: Callable[[str, int], list[dict]],
    is_empty: bool,
    top_k: int = 4,
) -> dict:
    """Backend-agnostic answer composition. `retrieve_fn(query, top_k)` must
    return hits shaped like `{chunk_id, source, text, kind, line_start,
    line_end, score}` ranked by descending similarity."""
    from src.policy_reasoner import (
        compose_defect_eligibility_answer,
        is_defect_eligibility_question,
    )

    query = (query or "").strip()
    injection_flags = [p.pattern for p in INJECTION_PATTERNS if p.search(query)]

    if not query:
        return _abstain(
            "Please provide a question about return, warranty, delivery, billing, or order fulfillment policy.",
            [],
            injection_flags,
        )

    if not DOMAIN_KEYWORDS_RE.search(query):
        return _abstain(
            "This question does not appear to relate to return, warranty, delivery, billing, or order-fulfillment "
            "policy, so there is nothing in the company knowledge base to ground an answer in.",
            [],
            injection_flags,
        )

    if is_empty:
        return _abstain(
            "The policy knowledge base is empty or unavailable, so there is no supporting evidence to answer from.",
            [],
            injection_flags,
        )

    hits = retrieve_fn(query, top_k)
    if not hits:
        return _abstain("No policy content matched this question.", [], injection_flags)

    max_score = hits[0]["score"]

    unsupported_reason = next(
        (msg for pat, msg in UNSUPPORTED_PROBES if pat.search(query)), None
    )
    if unsupported_reason:
        known_snippet = _known_context_snippet(hits)
        text = f"The company policies do not address {unsupported_reason}."
        if known_snippet:
            text += (
                f" What the policies do state, which may be related: {known_snippet}"
            )
        return _abstain(text, hits[:2], injection_flags, partial=bool(known_snippet))

    if max_score < SIM_THRESHOLD_PARTIAL:
        return _abstain(
            "Insufficient supporting information in the company policies to answer this question confidently.",
            hits[:1],
            injection_flags,
        )

    if max_score < SIM_THRESHOLD_SUFFICIENT:
        top_sources = sorted(
            {h["source"] for h in hits if h["score"] >= SIM_THRESHOLD_PARTIAL}
        )
        return _abstain(
            f"This question is only loosely related to content in {', '.join(top_sources)}; there is not enough "
            "specific supporting detail to give a confident answer. Could you specify the product, timeframe, or "
            "exact aspect of the policy you mean?",
            hits[:3],
            injection_flags,
            partial=True,
        )

    sufficient_hits = [h for h in hits if h["score"] >= SIM_THRESHOLD_PARTIAL]

    if is_defect_eligibility_question(query):
        warranty_hits = [
            h for h in sufficient_hits if h["source"] == "Warranty_Policy.txt"
        ]
        return_hits = [h for h in sufficient_hits if h["source"] == "Return_Policy.txt"]
        composed = compose_defect_eligibility_answer(query, warranty_hits, return_hits)
        if composed:
            citations = sorted({h["source"] for h in warranty_hits + return_hits})
            return {
                "answer": composed.answer,
                "citations": citations,
                "sufficient": True,
                "evidence": [_evidence_entry(h) for h in warranty_hits + return_hits],
                "injection_flags": injection_flags,
                "method": "policy_reasoner+retrieval",
            }

    return _compose_extractive(sufficient_hits, injection_flags)

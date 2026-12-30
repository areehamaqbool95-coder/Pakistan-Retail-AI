"""Task 3: five narrow, typed agents orchestrated by a rule-based Manager.

Each agent has a single responsibility and a typed `AgentResult` contract
(agent name, status, human-readable summary, structured data). The Manager
extracts intent/entities (src/intent_entities.py), delegates ONLY to the
agents a given query actually needs, and records a real trace of what ran -
no agent is invoked "for show", and nothing in the trace is fabricated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import RAG_BACKEND
from src.intent_entities import ExtractedEntities, detect_intent
from src.schemas import ALLOWED_CITIES
from src.task1_analytics import run_pipeline
from src.task1_classifier import classify_text

UNITS_METRIC_RE = re.compile(r"\bunits?\b|\bquantity\b|\bsold\b", re.I)


@dataclass
class AgentResult:
    agent: str
    status: str  # "ok" | "no_data" | "error"
    summary: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
        }


@dataclass
class ManagerResponse:
    query: str
    routed_to: list[str]
    entities: dict
    answer: str
    citations: list[str]
    trace: list[dict]
    warnings: list[str] = field(default_factory=list)
    agent_results: dict = field(default_factory=dict)


class DataAnalystAgent:
    """Real data service: computes requested rankings/metrics/filters from
    the cleaned, joined, revenue-computed order data (src/revenue.py)."""

    def __init__(self, merged: pd.DataFrame):
        self.merged = merged

    def run(self, entities: ExtractedEntities, metric: str = "revenue") -> AgentResult:
        if entities.unmatched_city_mention:
            return AgentResult(
                "Data Analyst Agent",
                "no_data",
                f"'{entities.unmatched_city_mention}' is not a recognized city. Valid cities: {sorted(ALLOWED_CITIES)}.",
                {"requested_city": entities.unmatched_city_mention},
            )
        if entities.unmatched_product_mention:
            return AgentResult(
                "Data Analyst Agent",
                "no_data",
                f"'{entities.unmatched_product_mention}' is not a recognized product in this catalog.",
                {"requested_product": entities.unmatched_product_mention},
            )

        df = (
            self.merged[self.merged["is_realized_sale"]]
            if not entities.status
            else self.merged
        )
        filters_applied: dict = {}
        if entities.status:
            df = df[df["status"] == entities.status]
            filters_applied["status"] = entities.status
        if entities.city:
            df = df[df["city"] == entities.city]
            filters_applied["city"] = entities.city
        if entities.product_name:
            df = df[df["product_name"] == entities.product_name]
            filters_applied["product_name"] = entities.product_name
        if entities.product_category:
            df = df[df["category"] == entities.product_category]
            filters_applied["category"] = entities.product_category
        if entities.month:
            df = df[df["month"].str.endswith(f"-{entities.month}")]
            filters_applied["month"] = entities.month

        if df.empty:
            return AgentResult(
                "Data Analyst Agent",
                "no_data",
                f"No orders match the requested filters: {filters_applied or 'none'}.",
                {"filters": filters_applied},
            )

        by_product = df.groupby("product_name", as_index=False).agg(
            net_pkr=("net_pkr", "sum"),
            units=("units", "sum"),
            order_count=("units", "count"),
        )
        by_revenue = by_product.sort_values("net_pkr", ascending=False).reset_index(
            drop=True
        )
        by_units = by_product.sort_values("units", ascending=False).reset_index(
            drop=True
        )
        top_by_metric = by_units.iloc[0] if metric == "units" else by_revenue.iloc[0]

        total_net = float(df["net_pkr"].sum())
        total_units = int(df["units"].sum())
        order_count = int(len(df))
        scope_note = (
            "completed orders only (realized-sales KPI)"
            if "status" not in filters_applied
            else f"status={entities.status}"
        )

        summary = (
            f"Scope: {scope_note}, filters={filters_applied or 'none'}. Total net revenue PKR {total_net:,.0f} "
            f"across {order_count:,} orders ({total_units:,} units). "
            f"Top product by {metric}: {top_by_metric['product_name']} "
            f"(PKR {top_by_metric['net_pkr']:,.0f}, {int(top_by_metric['units'])} units)."
        )
        return AgentResult(
            "Data Analyst Agent",
            "ok",
            summary,
            {
                "filters": filters_applied,
                "metric": metric,
                "total_net_pkr": total_net,
                "total_units": total_units,
                "order_count": order_count,
                "by_product_revenue": by_revenue.to_dict(orient="records"),
                "by_product_units": by_units.to_dict(orient="records"),
                "top_product": top_by_metric.to_dict(),
            },
        )


class ClassificationAgent:
    """Complaint counts/rates with ranked products; supports single-review
    classification and corpus-wide aggregation."""

    def __init__(
        self,
        category_counts: dict,
        defect_rates: list[dict],
        defect_order_rates: list[dict],
    ):
        self.category_counts = category_counts
        self.defect_rates = defect_rates
        self.defect_order_rates = defect_order_rates

    def run(self, entities: ExtractedEntities) -> AgentResult:
        if entities.classify_text:
            r = classify_text(entities.classify_text)
            return AgentResult(
                "Classification Agent",
                "ok",
                f"Classified as {r.category} (needs_review={r.needs_review}, confidence={r.confidence_level}). {r.rationale}",
                {
                    "input_text": entities.classify_text,
                    "category": r.category,
                    "needs_review": r.needs_review,
                    "confidence_level": r.confidence_level,
                    "matched_rules": r.matched_rules,
                    "rationale": r.rationale,
                },
            )

        if entities.product_name:
            row = next(
                (
                    d
                    for d in self.defect_rates
                    if d["product_name"] == entities.product_name
                ),
                None,
            )
            if not row or row["total_reviews"] == 0:
                return AgentResult(
                    "Classification Agent",
                    "no_data",
                    f"No review data linked to {entities.product_name}.",
                    {},
                )
            summary = (
                f"{entities.product_name}: {row['defect_reviews']} Product Defect reviews out of {row['total_reviews']} "
                f"total linked reviews ({row['rate_pct']:.2f}% defect rate)."
            )
            return AgentResult(
                "Classification Agent",
                "ok",
                summary,
                {"product_defect_rate": row, "category_counts": self.category_counts},
            )

        if not self.defect_rates:
            return AgentResult(
                "Classification Agent",
                "no_data",
                "No classified review data available.",
                {},
            )

        top_by_rate = self.defect_rates[0]
        top_by_count = max(self.defect_rates, key=lambda r: r["defect_reviews"])
        summary = (
            f"Review category counts: {self.category_counts}. Highest defect RATE: {top_by_rate['product_name']} "
            f"({top_by_rate['rate_pct']:.2f}%, {top_by_rate['defect_reviews']}/{top_by_rate['total_reviews']} reviews). "
            f"Most defect complaints by raw COUNT: {top_by_count['product_name']} ({top_by_count['defect_reviews']} "
            "defect reviews). Rate and raw count are reported separately because they can rank products differently "
            "when total review volume per product varies."
        )
        return AgentResult(
            "Classification Agent",
            "ok",
            summary,
            {
                "category_counts": self.category_counts,
                "defect_rates": self.defect_rates,
                "defect_reported_order_rates": self.defect_order_rates,
                "top_by_rate": top_by_rate,
                "top_by_count": top_by_count,
            },
        )


class KnowledgeAgent:
    """Grounded RAG over the six policy documents with visible citations.
    `rag` is either a ChromaDB-backed PolicyRAG or a numpy-backed
    NumpyPolicyIndex (src/vector_index_export.py) - both expose the same
    `.answer(query, top_k)` contract, kept at parity by
    tests/test_rag_parity.py."""

    def __init__(self, rag):
        self.rag = rag

    def run(self, query: str, top_k: int = 4) -> AgentResult:
        res = self.rag.answer(query, top_k=top_k)
        status = "ok" if res["sufficient"] else "no_data"
        return AgentResult("Knowledge Agent", status, res["answer"], res)


class RecommendationAgent:
    """Combines Data Analyst + Classification + Knowledge evidence into
    specific, policy-aligned, measurable suggestions. Never claims causation
    or guaranteed ROI, and never asserts an individual customer's eligibility.

    If the user's own query was too broad/generic for the Knowledge Agent to
    ground an answer in (e.g. "recommend improvements based on company
    policies" has no single matching policy fact), this agent issues ONE
    additional, targeted follow-up query derived from whatever product
    Classification/Data Analyst already flagged (e.g. "What is the warranty
    and return policy for Earbuds?") rather than silently dropping the
    policy half of its own job. That follow-up is a real extra agent call,
    not a canned string, and the Manager records it in the trace."""

    def __init__(self, knowledge_agent: "KnowledgeAgent"):
        self.knowledge_agent = knowledge_agent

    def run(
        self,
        query: str,
        analyst: AgentResult | None,
        classification: AgentResult | None,
        knowledge: AgentResult | None,
    ) -> tuple[AgentResult, AgentResult | None]:
        if not any(
            r is not None and r.status == "ok"
            for r in (analyst, classification, knowledge)
        ):
            return (
                AgentResult(
                    "Recommendation Agent",
                    "no_data",
                    "A recommendation needs at least one upstream agent (analytics, classification, or policy) to have "
                    "returned usable data for this query, and none did.",
                    {"based_on": []},
                ),
                None,
            )

        lines: list[str] = []
        kpis: list[str] = []
        citations: list[str] = []
        based_on: list[str] = []
        flagged_product: str | None = None

        if (
            classification
            and classification.status == "ok"
            and "top_by_rate" in classification.data
        ):
            top = classification.data["top_by_rate"]
            flagged_product = top["product_name"]
            lines.append(
                f"Prioritize quality review for {top['product_name']}: it has the highest defect review rate at "
                f"{top['rate_pct']:.2f}% ({top['defect_reviews']} of {top['total_reviews']} linked reviews)."
            )
            target = max(5.0, round(top["rate_pct"] / 2, 1))
            kpis.append(
                f"Target: reduce {top['product_name']}'s defect review rate from {top['rate_pct']:.1f}% to under {target:.1f}% within two quarters."
            )
            based_on.append("Classification Agent")
        elif (
            classification
            and classification.status == "ok"
            and "product_defect_rate" in classification.data
        ):
            row = classification.data["product_defect_rate"]
            flagged_product = row["product_name"]
            lines.append(
                f"{row['product_name']} defect rate is {row['rate_pct']:.2f}% ({row['defect_reviews']}/{row['total_reviews']}); monitor against the fleet-wide distribution before reallocating QA resources."
            )
            based_on.append("Classification Agent")

        if analyst and analyst.status == "ok" and "top_product" in analyst.data:
            tp = analyst.data["top_product"]
            flagged_product = flagged_product or tp["product_name"]
            lines.append(
                f"Revenue context: {tp['product_name']} accounts for PKR {tp['net_pkr']:,.0f} in the filtered scope, "
                "so any quality or fulfillment issue on it has outsized revenue exposure relative to lower-revenue SKUs."
            )
            based_on.append("Data Analyst Agent")

        knowledge_followup: AgentResult | None = None
        effective_knowledge = knowledge
        if (not knowledge or knowledge.status != "ok") and flagged_product:
            targeted_query = f"What is the warranty and return policy for {flagged_product}?"
            knowledge_followup = self.knowledge_agent.run(targeted_query)
            if knowledge_followup.status == "ok":
                effective_knowledge = knowledge_followup

        if effective_knowledge and effective_knowledge.status == "ok":
            lines.append(
                f"Align any customer-facing action with existing policy rather than ad hoc promises: {effective_knowledge.data.get('answer', '')[:260]}"
            )
            citations = effective_knowledge.data.get("citations", [])
            based_on.append("Knowledge Agent")
        elif knowledge_followup is not None:
            lines.append(
                "No specific policy clause could be grounded for this recommendation even after a targeted lookup; "
                "any customer-facing action should still be checked against the current policy documents manually."
            )

        if not lines:
            lines.append(
                "No single product or complaint pattern had enough supporting evidence from the available agents to justify a targeted recommendation for this specific query."
            )

        lines.append(
            "These are data-driven suggestions for management review, not confirmed root causes, guaranteed outcomes, "
            "ROI projections, or a determination of any individual customer's warranty/refund eligibility."
        )

        result = AgentResult(
            "Recommendation Agent",
            "ok",
            " ".join(lines),
            {"kpis": kpis, "citations": citations, "based_on": based_on},
        )
        return result, knowledge_followup


class MultiAgentOrchestrator:
    """The Manager Agent: parses intent/entities, delegates to only the
    agents a query needs, composes the final answer, and returns a real
    trace of what was invoked."""

    def __init__(self, data_root: Path | None = None, write_outputs: bool = True):
        kwargs = {"data_root": data_root} if data_root else {}
        pipeline = run_pipeline(write_outputs=write_outputs, **kwargs)
        self.merged = pipeline["merged"]
        self.analytics = pipeline["analytics"]

        if RAG_BACKEND == "numpy":
            from src.vector_index_export import NumpyPolicyIndex

            self.rag = NumpyPolicyIndex()
        else:
            from src.task2_rag import PolicyRAG

            self.rag = PolicyRAG()

        self.data_analyst = DataAnalystAgent(self.merged)
        self.classification_agent = ClassificationAgent(
            self.analytics["reviews"]["category_counts"],
            self.analytics["reviews"]["defect_rates"],
            self.analytics["reviews"]["defect_reported_order_rates"],
        )
        self.knowledge_agent = KnowledgeAgent(self.rag)
        self.recommendation_agent = RecommendationAgent(self.knowledge_agent)

    def handle(self, query: str) -> ManagerResponse:
        query = (query or "").strip()
        trace: list[dict] = [
            {
                "agent": "Manager Agent",
                "status": "ok",
                "summary": f"Received query: {query!r}"
                if query
                else "Received empty query.",
            }
        ]

        if not query:
            return ManagerResponse(
                query=query,
                routed_to=["Manager Agent"],
                entities={},
                answer="Please provide a question.",
                citations=[],
                trace=trace,
                warnings=["empty_query"],
            )

        intent = detect_intent(query)
        entities_dict = {
            k: v for k, v in intent.entities.__dict__.items() if v not in (None, "")
        }

        if intent.is_unknown:
            trace.append(
                {
                    "agent": "Manager Agent",
                    "status": "unknown_intent",
                    "summary": "No sales-analytics, classification, policy, or recommendation keywords were detected.",
                }
            )
            return ManagerResponse(
                query=query,
                routed_to=["Manager Agent"],
                entities=entities_dict,
                answer=(
                    "I can help with sales analytics (revenue/units by product, city, month, or status), review "
                    "classification and defect rates, company policy questions (refunds, warranty, delivery, "
                    "billing, order fulfillment), or improvement recommendations. Could you rephrase your question "
                    "around one of those areas?"
                ),
                citations=[],
                trace=trace,
                warnings=["unknown_intent"],
            )

        metric = "units" if UNITS_METRIC_RE.search(query) else "revenue"
        routed = ["Manager Agent"]
        results: dict[str, AgentResult] = {}

        if "Data Analyst Agent" in intent.agents:
            r = self.data_analyst.run(intent.entities, metric=metric)
            results["analyst"] = r
            routed.append(r.agent)
            trace.append({"agent": r.agent, "status": r.status, "summary": r.summary})

        if "Classification Agent" in intent.agents:
            r = self.classification_agent.run(intent.entities)
            results["classification"] = r
            routed.append(r.agent)
            trace.append({"agent": r.agent, "status": r.status, "summary": r.summary})

        if "Knowledge Agent" in intent.agents:
            r = self.knowledge_agent.run(query)
            results["knowledge"] = r
            routed.append(r.agent)
            trace.append(
                {
                    "agent": r.agent,
                    "status": r.status,
                    "summary": r.summary,
                    "injection_flags": r.data.get("injection_flags", []),
                }
            )

        if "Recommendation Agent" in intent.agents:
            r, followup = self.recommendation_agent.run(
                query,
                results.get("analyst"),
                results.get("classification"),
                results.get("knowledge"),
            )
            if followup is not None:
                # A real, additional Knowledge Agent call the Recommendation
                # Agent made on its own initiative - recorded in the trace
                # and counted in routed_to like any other agent invocation.
                routed.append(followup.agent)
                trace.append({
                    "agent": followup.agent,
                    "status": followup.status,
                    "summary": f"[targeted follow-up for Recommendation Agent] {followup.summary}",
                })
                if "knowledge" not in results or results["knowledge"].status != "ok":
                    results["knowledge"] = followup
            results["recommendation"] = r
            routed.append(r.agent)
            trace.append({"agent": r.agent, "status": r.status, "summary": r.summary})

        answer, citations = self._compose_final(results)
        warnings = (
            ["partial_or_no_data"]
            if any(r.status == "no_data" for r in results.values())
            else []
        )

        return ManagerResponse(
            query=query,
            routed_to=routed,
            entities=entities_dict,
            answer=answer,
            citations=citations,
            trace=trace,
            warnings=warnings,
            agent_results={k: r.to_dict() for k, r in results.items()},
        )

    @staticmethod
    def _compose_final(results: dict[str, AgentResult]) -> tuple[str, list[str]]:
        if "recommendation" in results:
            r = results["recommendation"]
            return r.summary, r.data.get("citations", [])
        if len(results) == 1:
            only = next(iter(results.values()))
            citations = (
                only.data.get("citations", [])
                if only.agent == "Knowledge Agent"
                else []
            )
            return only.summary, citations
        parts = [r.summary for r in results.values()]
        citations: list[str] = []
        for r in results.values():
            if r.agent == "Knowledge Agent":
                citations = r.data.get("citations", [])
        return " ".join(parts), citations

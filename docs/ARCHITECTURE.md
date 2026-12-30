# Architecture

## Layers

1. **Validation & cleaning** (`src/schemas.py`, `src/data_validation.py`) - the only place raw CSVs are read. Produces cleaned DataFrames plus a `ValidationReport` (counts, issues, quarantined rows). Nothing downstream ever re-reads the raw files.
2. **Revenue math** (`src/revenue.py`) - `Decimal`-exact gross/discount/net, filtered/grouped aggregations, status breakdown.
3. **Classification** (`src/task1_classifier.py`) - deterministic regex-rule engine, five categories, negation-aware, ambiguity-flagged.
4. **Charts & EDA** (`src/charts.py`, `src/eda_report.py`) - six PNG charts + CSV tables + a markdown EDA report, all regenerated from live data on every pipeline run.
5. **RAG** (`src/rag_chunking.py`, `src/task2_rag.py`, `src/rag_answer_composer.py`, `src/policy_reasoner.py`) - chunk -> embed -> store -> retrieve -> compose-or-abstain. The answer-composition logic (abstain rules, domain gate, unsupported-topic probes, injection detection, the day-threshold policy reasoner) lives in one shared module (`rag_answer_composer.py`) used by both the ChromaDB backend and the serverless numpy backend, so they cannot silently diverge.
6. **Serverless RAG mirror** (`src/vector_index_export.py`, `src/local_embedder.py`) - a frozen, parity-tested export of the same embeddings for Vercel, avoiding chromadb's heavy transitive dependencies in the serverless bundle.
7. **Agents** (`src/intent_entities.py`, `src/task3_agents.py`) - `MultiAgentOrchestrator` (Manager) extracts intent/entities with rule-based regexes, delegates to only the agents a query needs, and composes a final answer with a real trace.
8. **API** (`api/index.py`) - FastAPI, one shared process-cached orchestrator instance, Pydantic-validated request/response schemas, no secrets or tracebacks ever returned to the client.
9. **Frontend** (`public/index.html`) - a single page, vanilla JS, Tailwind CDN for styling, fetches every number from the live API; no hardcoded KPIs/charts/agent responses. Lives under `public/` because Vercel serves that directory automatically at the platform/CDN level with zero application code (see the Vercel-deployment note below).

## Why two RAG backends

ChromaDB pulls in `kubernetes`, `opentelemetry-*`, `posthog`, and gRPC client libraries as transitive dependencies - harmless locally, but unnecessary bulk (and a larger attack surface) for a Vercel serverless function that only ever needs vector cosine-similarity search over 15 small chunks. `src/vector_index_export.py` exports the exact same embeddings chromadb already computed, and `src/local_embedder.py` re-implements chromadb's own embedding algorithm (same ONNX model file, same tokenizer settings, same mean-pooling + L2-normalize math) using only `onnxruntime` + `tokenizers`. `tests/test_rag_parity.py` proves the two backends agree exactly (0.0 score difference) rather than assuming it.

## Why no Mangum

Vercel's Python runtime detects a top-level `app` ASGI object and serves it directly; FastAPI apps don't need the Mangum AWS-Lambda adapter the original starter scaffold included. `api/index.py` exports `app` directly.

## Why no `vercel.json` rewrite, and why `public/`

Listing `fastapi` in `requirements.txt` makes Vercel auto-detect this as a FastAPI "framework preset" project - in that mode the app handles every request natively, and a custom rewrite rule actively conflicts with it (confirmed by deploying with one: every request's path was overwritten with the literal rewrite destination string, so all `/api/*` routes 404'd in production). `vercel.json` therefore has no `rewrites` block; `api/index.py`'s own `/api/*` routes receive real, unmodified request paths. `public/index.html` is served by Vercel's platform/CDN layer with zero application code involved - per Vercel's own guidance, a plain `public/` directory should never be `app.mount()`-ed, since Vercel already handles it outside the function entirely. See `docs/VERIFICATION.md` section 10 for how this was root-caused against a live, broken deployment rather than guessed.

## Data flow for a single `/api/ask` request

```
request -> api/index.py:ask() -> MultiAgentOrchestrator.handle(query)
    -> intent_entities.detect_intent(query)   # which agents + what entities
    -> DataAnalystAgent / ClassificationAgent / KnowledgeAgent   (only the ones selected)
    -> RecommendationAgent (if requested; consumes the above agents' real outputs)
    -> ManagerResponse { routed_to, entities, answer, citations, trace, warnings }
```
No agent writes to disk or re-indexes anything on the request path; the pipeline and RAG index are built once per process and reused.

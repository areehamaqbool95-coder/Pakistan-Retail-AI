# Pakistan Retail AI - Retail Intelligence Platform

A fully functional, tested retail analytics + RAG + multi-agent system built against the Pakistan Retail AI hackathon dataset. Every number on the dashboard, in `outputs/`, and in agent answers is computed live by the Python pipeline from the supplied CSVs and policy documents - nothing is hardcoded.

## What this is

- **Task 1** - deterministic data cleaning/validation, exact revenue math (gross/discount/net), a rule-based 5-category review classifier, defect-rate analytics, 6 charts, and an EDA report.
- **Task 2** - a real evidence-grounded RAG system over the six company policy documents: paragraph/clause chunking, a genuine local sentence-embedding model (no API key), ChromaDB vector storage, bounded top-k retrieval, and an abstain-when-unsupported answer composer with visible citations.
- **Task 3** - five narrow, typed agents (Manager, Data Analyst, Classification, Knowledge, Recommendation) orchestrated by rule-based intent/entity extraction, with a real execution trace.
- A FastAPI backend (`api/index.py`) exposing `/api/health`, `/api/analytics`, `/api/complaints`, `/api/classify`, `/api/rag`, `/api/ask`, and a single-page dashboard (`public/index.html`) wired to those live endpoints.
- No LLM or external API key anywhere - the classifier, RAG composer, and multi-agent system are fully deterministic and keyless by design.

See `docs/DATA_DICTIONARY.md`, `docs/RUBRIC_MATRIX.md`, and `docs/VERIFICATION.md` for the detailed, evidence-backed breakdown.

## Quick start

### Prerequisites
- Python **3.10** or **3.12** (pinned/tested on 3.10.0; chromadb/onnxruntime do not yet have wheels for 3.13 on all platforms).
- No API keys required for the default demo.

### Windows PowerShell
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt     # full local/CI set: runtime + chromadb/matplotlib + test tooling
python -m playwright install chromium   # only needed for the browser smoke tests
python -m scripts.run_all               # one-command pipeline: clean -> analytics -> charts -> RAG index -> demo queries
uvicorn api.index:app --reload --port 8000
# open http://127.0.0.1:8000/
```

Dependency files: `requirements.txt` is the lean production/runtime set (also what Vercel scans to auto-detect the FastAPI framework preset and bundles for the deployed function - deliberately excludes chromadb/matplotlib). `requirements-local.txt` adds chromadb + matplotlib for the full local pipeline (chart generation, ChromaDB-backed RAG). `requirements-dev.txt` adds pytest/ruff/playwright on top of that. For local development always install `requirements-dev.txt`.

> **Note on this development machine**: the standard `venv`/`virtualenv` launcher could not spawn its own interpreter here (a managed-endpoint process-chaining restriction, not a code issue) - dependencies were installed directly into a dedicated Python 3.10 interpreter instead. Use a normal venv on an unrestricted machine; it works identically. See `docs/VERIFICATION.md`.

### Unix / macOS
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m playwright install chromium
python -m scripts.run_all
uvicorn api.index:app --reload --port 8000
```

### Running tests
```bash
python -m pytest -v
```
155 tests covering schema/dedup/FK validation, exact revenue reconciliation against an independent audit baseline, full classifier category coverage + unseen paraphrases, defect-rate math, chart/output integrity, RAG chunking/retrieval/abstain/reindex behaviour, ChromaDB-vs-serverless retrieval parity, extensive unseen policy-question paraphrases and additional unsupported-in-domain questions, all six official agent demo queries plus variants and paraphrases, multi-category/multi-product recommendation coverage, API request validation, and a headless-browser smoke test of the dashboard.

## One-command pipeline

```bash
python -m scripts.run_all
```
Cleans and validates `Hackathon/orders.csv` / `products.csv` / `reviews.csv`, computes revenue and defect-rate analytics, generates 6 charts, classifies all 1,200 reviews, builds/syncs the policy RAG index, exports a serverless-safe copy of the vector index, and runs the six official + twelve variant demo queries end-to-end - writing every result to `outputs/`. Running it twice produces byte-identical `analytics_summary.json` and `classified_reviews.csv` (verified in `docs/VERIFICATION.md` and in CI).

## Architecture

```
Hackathon/*.csv, Knowledge_Base/*.txt
        |
        v
src/data_validation.py  -> src/revenue.py -> src/task1_classifier.py -> src/charts.py / src/eda_report.py
        |                                                                       |
        v                                                                       v
src/rag_chunking.py -> src/task2_rag.py (ChromaDB + local ONNX embeddings)   outputs/*.json, *.csv, charts/*.png
        |
        v
src/vector_index_export.py  (frozen, serverless-safe mirror; parity-tested)
        |
        v
src/task3_agents.py (Manager / Data Analyst / Classification / Knowledge / Recommendation)
        |
        v
api/index.py (FastAPI)  <-->  index.html (dashboard)
```

Local/dev/CI use the full ChromaDB + bundled ONNX embedding backend (`RAG_BACKEND=chroma`, the default). The Vercel deployment uses `RAG_BACKEND=numpy`: a frozen exported index plus a standalone `onnxruntime`+`tokenizers` embedder (`src/local_embedder.py`) that reproduces chromadb's embeddings bit-for-bit (`tests/test_rag_parity.py`), avoiding chromadb's heavy transitive dependencies (kubernetes/opentelemetry/posthog/grpc clients) in the serverless bundle.

## Deployment

- **GitHub**: this repository is published, under the intended project owner's own account, at the URL recorded in `Submission_Links.md`. The CI workflow (`.github/workflows/ci.yml`) runs automatically on every push to `main`; see `Submission_Links.md` for the latest run ID/status/link. The repository is **public** (made so with the project owner's explicit approval after a final security/privacy/git-history audit found no secrets, real customer PII, or license conflicts) - the repository and every CI run are viewable without authentication; see `docs/EVALUATOR_ACCESS.md` for the (now unnecessary) private-repo access options kept as reference.
- **Vercel**: deployed via direct CLI upload (`vercel --prod`) to the project owner's own Vercel account/project rather than through GitHub Git-integration, so the deployment is not tied to any particular GitHub account and can be re-deployed/transferred independently. See `Submission_Links.md` for the live production URL.

## Development disclosure

This project was built with an AI coding assistant (Claude Code) under the project owner's direction and review - the owner directed scope, verified every figure against independent computation, and approved each deployment step. No part of the running application (classifier, RAG retrieval/composition, or agent logic) calls an LLM or any external AI API at request time; see "Known limitations" below.

## Known limitations (explicit, not hidden)

- `examples.csv` and the original starter `README.txt` were not supplied with this dataset (see `docs/DATA_DICTIONARY.md` for the full explanation) and have not been fabricated.
- The 25-distinct-review-text classification fixture is an author-created regression check, not independently supplied ground truth - see `docs/DATA_DICTIONARY.md`.
- Revenue figures reflect recorded order value after discount, not confirmed cash collection or refund timing (no payment-ledger fields exist in the dataset).
- There is no LLM or external API integration anywhere in this codebase - the classifier, RAG composer, and multi-agent system are fully deterministic, offline, and keyless by design and by preference, not as an untested fallback.

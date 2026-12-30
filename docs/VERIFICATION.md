# Verification Log

All commands below were actually executed against this codebase during development (Windows 11, Python 3.10.0, this repository's commit history). This is a log of real runs, not a template.

## Environment note

`python -m venv` / `virtualenv` could not spawn their own interpreter process on this machine (`Unable to create process using '<python.exe> --version'`) - consistent with an endpoint-security policy blocking process-chaining from a freshly-written executable, not a bug in this project. Dependencies were installed directly into a dedicated Python 3.10.0 interpreter instead (`pip install -r requirements-dev.txt`), which behaves identically to a venv since that interpreter is not used for anything else. A normal `venv` is expected to work on an unrestricted machine.

## 1. Baseline reconciliation (independent audit vs. live computation)

Computed directly from `Hackathon/orders.csv`/`products.csv`/`reviews.csv` with pandas, independently of the application code, then cross-checked against `src/data_validation.py` + `src/revenue.py`:

```
raw orders rows: 5015
exact duplicate rows to drop (keep first): 15
cleaned rows: 5000
rows with order_id appearing >1 time after exact-dedup: 0
status counts: Completed 4505, Returned 285, Cancelled 210
date range: 2026-01-01 to 2026-06-30
cities: Islamabad, Karachi, Lahore, Multan, Peshawar
products: 12, categories: 4
reviews: 1200 rows, 1200 unique review_id, 25 distinct review_text, 0 orphans

COMPLETED ONLY: gross=107295600  discount=10787240.0  net=96508360.0  units=13422
ALL-STATUS net (discounted value): 107427190.0
Top product (completed net): Cooler = 24508150.0
Top product (completed units): Keyboard = 1172
City net (completed): Karachi 20130195.0, Multan 20064055.0, Peshawar 19368995.0,
                       Lahore 18889125.0, Islamabad 18055990.0
```
Every figure above matches `AUDIT_BASELINE.json` exactly and matches `outputs/analytics_summary.json` exactly - the application was not hardcoded to these numbers; they fall out of `src/data_validation.py` + `src/revenue.py` run against the live CSVs (`tests/test_revenue.py`, `tests/test_data_validation.py`).

## 2. Classifier reconciliation

```python
reviews = pd.read_csv("Hackathon/reviews.csv")
classify_reviews_df(reviews)["category"].value_counts()
# Positive Feedback    639
# Delivery             190
# Product Defect       184
# Billing              102
# Order Fulfillment     85
```
Matches `AUDIT_BASELINE.json::analyst_review_counts` exactly, produced by general phrase/regex rules (not a lookup table keyed on the 25 observed strings - see `src/task1_classifier.py` docstring and `docs/DATA_DICTIONARY.md`).

Defect rates for all 12 products matched the independent audit exactly, e.g. Earbuds 37/112 = 33.0357%, Mouse 20/97 = 20.6186%, Headphones 22/118 = 18.6441%.

## 3. Deterministic pipeline (run twice)

```
$ python -m scripts.run_all   # run 1
$ python -m scripts.run_all   # run 2
$ diff run1/analytics_summary.json run2/analytics_summary.json   # no output - identical
$ diff run1/classified_reviews.csv run2/classified_reviews.csv   # no output - identical
```
Also enforced as a CI step (`.github/workflows/ci.yml`).

## 4. RAG calibration

Raw cosine-similarity scores collected for 8 answerable vs. 8 unsupported/out-of-domain questions against the 15-chunk corpus showed real overlap (e.g. "Can I get my refund sent to a different bank account?" scored 0.600, higher than the clearly-answerable "What happens if I was charged twice?" at 0.510), confirming similarity alone cannot separate "topically related" from "fact actually present" - exactly the risk the master prompt calls out. This is why `src/rag_answer_composer.py` adds a domain-keyword gate and named unsupported-topic probes rather than relying on a bare threshold. One real gap this testing caught and fixed: "What is the weather like in Karachi today?" initially scored 0.44 (above the first-draft threshold) purely from sharing the word "Karachi" with `Delivery_Policy.txt`; the domain-keyword gate now catches this class of false positive directly (`tests/test_rag.py::test_unsupported_and_out_of_domain_queries_abstain`).

Final thresholds: `SIM_THRESHOLD_SUFFICIENT=0.50`, `SIM_THRESHOLD_PARTIAL=0.35` (`src/rag_answer_composer.py`).

## 5. ChromaDB vs. serverless-numpy backend parity

For 7 representative queries, `src/vector_index_export.py::NumpyPolicyIndex` (onnxruntime+tokenizers only) returned **identical top-4 chunk IDs and similarity scores to 4 decimal places (max diff = 0.0)** versus the live ChromaDB-backed `PolicyRAG`, and identical `sufficient`/`citations` decisions (`tests/test_rag_parity.py`, 14 tests, all passed).

## 6. Full test suite

```
$ python -m pytest -q
........................................................................ [ 55%]
..........................................................               [100%]
130 passed in 41.74s
```
Breakdown: test_agents.py (23), test_api.py (17), test_charts.py (2), test_classifier.py (10), test_data_validation.py (12), test_defect_rates.py (5), test_frontend_smoke.py (4, headless-Chromium via Playwright), test_rag.py (24), test_rag_chunking.py (10), test_rag_parity.py (14), test_revenue.py (9).

One real bug this suite caught and fixed before it reached the frontend: the first Manager routing regexes used bare-stem `\b...\b` patterns (`\bpolic\b`, `\binvestigat\b`, `\bcomplaint\b`) which structurally cannot match their own inflected forms ("polic**ies**", "investigat**e**", "complaint**s**") because there is no word-boundary between the stem and suffix. This silently broke official demo queries #4 ("Which products should management investigate first?") and #6 ("Analyze customer complaints and recommend improvements based on company policies.") - both fell through to "unknown intent" / under-routed. Fixed by switching every stem to `\w*`-suffixed matching (`src/intent_entities.py`); confirmed via `tests/test_agents.py::test_official_queries_route_to_expected_agents`, which now passes for all 6 official queries.

A second real gap: "I got billed twice for the same order." (an unseen paraphrase, not one of the 25 known strings) fell through to the Order Fulfillment default because the classifier only recognized "charged twice", not "billed twice". Fixed by adding `billed twice` / `double billed` patterns to the Billing category (`src/task1_classifier.py`); confirmed via `tests/test_classifier.py::test_unseen_paraphrases_generalize`.

## 7. Lint

```
$ python -m ruff check src api scripts tests
All checks passed!
```

## 8. Security review

- `grep`-scanned all tracked source/doc/config files for API-key patterns (`sk-...`), the developer's email/GitHub username, and the machine's Windows username: only compiled `__pycache__/*.pyc` files (already `.gitignore`d, never committed) embedded the local filesystem path; no tracked source file contains any of it.
- `.env.example` contains no real secrets (all values blank/placeholder).
- `.gitignore` excludes `.env`, `.venv`, `__pycache__`, `outputs/chroma_db` (rebuildable local vector index), IDE/AI-agent caches.
- No `innerHTML` assignment of untrusted content in `index.html` (all dynamic text goes through the `esc()` HTML-escaping helper before insertion); no API keys in browser JS.
- The RAG/agent layers never execute instructions found in user input or retrieved documents - verified by the prompt-injection test cases in `tests/test_rag.py::test_prompt_injection_is_not_executed` and `tests/test_agents.py::test_prompt_injection_query_does_not_break_routing`.

## 9. Browser smoke test (Playwright, headless Chromium)

Launched the real FastAPI app with uvicorn and drove `index.html` end-to-end: Overview KPIs showed the live PKR 96,508,360 completed net revenue (not the old scaffold's hardcoded "PKR 18.42M"/"Earbuds Pro"), the Sales tab's city filter correctly re-queried `/api/analytics`, the Classifier/Policy Q&A/Multi-Agent tabs all round-tripped through the real API, zero browser console/page errors were recorded, and a 375px mobile viewport rendered with no horizontal overflow. Screenshots captured during this session: see `Evidence/04_Live_Dashboard.png` in the final submission package.

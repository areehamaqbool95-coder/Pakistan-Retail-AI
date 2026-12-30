# Verification Log

All commands below were actually executed against this codebase during development (Windows 11, Python 3.10.0, this repository's commit history). This is a log of real runs, not a template.

**A note on `AUDIT_BASELINE.json`**: this is the hackathon's own independently-computed audit file, used only to cross-check this project's figures during development, and is deliberately **not included** in this submission (the hackathon's own packaging instructions exclude its instruction/audit bundle and any development-assistant tooling files from the deliverable). It is named below only to describe how the independent reconciliation was performed. Every figure it establishes that this project actually depends on is reproduced directly - either inline below or in `outputs/analytics_summary.json` and `outputs/validation_report.json`, both of which **are** included in this package - so nothing in this documentation set requires access to a file outside the submission.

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
Every figure above matches the hackathon's independent audit baseline exactly, and matches `outputs/analytics_summary.json` (included in this package) exactly - the application was not hardcoded to these numbers; they fall out of `src/data_validation.py` + `src/revenue.py` run against the live CSVs (`tests/test_revenue.py`, `tests/test_data_validation.py`).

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
Matches the hackathon's independent audit review-category counts exactly (639/190/184/102/85 - also reproduced in `outputs/analytics_summary.json`), produced by general phrase/regex rules, not a lookup table keyed on the 25 observed strings (see `src/task1_classifier.py` docstring and `docs/DATA_DICTIONARY.md`).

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
- No `innerHTML` assignment of untrusted content in `public/index.html` (all dynamic text goes through the `esc()` HTML-escaping helper before insertion); no API keys in browser JS.
- The RAG/agent layers never execute instructions found in user input or retrieved documents - verified by the prompt-injection test cases in `tests/test_rag.py::test_prompt_injection_is_not_executed` and `tests/test_agents.py::test_prompt_injection_query_does_not_break_routing`.

## 9. Browser smoke test (Playwright, headless Chromium)

Launched the real FastAPI app with uvicorn and drove `public/index.html` end-to-end: Overview KPIs showed the live PKR 96,508,360 completed net revenue (not the old scaffold's hardcoded "PKR 18.42M"/"Earbuds Pro"), the Sales tab's city filter correctly re-queried `/api/analytics`, the Classifier/Policy Q&A/Multi-Agent tabs all round-tripped through the real API, zero browser console/page errors were recorded, and a 375px mobile viewport rendered with no horizontal overflow. The same checks were repeated directly against the live Vercel production URL after deployment (not just localhost) - see `Submission_Links.md` for the verified endpoint list and `Evidence/04_Live_Dashboard.png`.

## 10. Independent-audit corrective pass

An independent technical audit of the initially packaged ZIP (integrity, SHA-256, dataset preservation, and metrics all passed) found several genuine, specific issues, since fixed and regression-tested:

1. **Refund-policy answer incomplete + unrelated text included.** The RAG extractive composer took only one chunk per source document, so the "Approved refunds take 5-7 business days" clause (a second Billing_Policy.txt chunk) was silently dropped from the refund-policy answer, while a weakly-related Warranty_Policy.txt chunk (0.365 similarity, below the 0.50 sufficiency bar) rode along as a second source. Reproduced, root-caused, and fixed in `src/rag_answer_composer.py::_compose_extractive` - all chunks from the lead document are now included if they clear the partial-relevance bar, while a different document is only pulled in if it independently clears the full sufficiency bar. Verified: the refund-policy answer now states both clauses with a single, precise `Billing_Policy.txt` citation and no warranty text. See `tests/test_rag.py::test_refund_policy_includes_both_billing_clauses_no_unrelated_warranty`.
2. **Arbitrary 260-character truncation.** `RecommendationAgent` truncated retrieved policy text to 260 characters, which could (and did) cut off mid-sentence. Removed entirely; full text is now always used. See `tests/test_agents.py::test_recommendation_never_truncates_policy_text_mid_sentence`.
3. **Official query #6 was not comprehensive.** `RecommendationAgent` previously surfaced only the single top defect-rate product and a generic policy line. Rewritten to report the full complaint-category breakdown (Delivery/Product Defect/Billing/Order Fulfillment, with real counts, percentages of total reviews, and a concrete action per category), and to combine multiple real `Knowledge Agent` lookups (one per significant category plus the top defect-rate product) rather than a single generic call. See `tests/test_agents.py::test_investigation_query_covers_all_complaint_categories`, `test_query_6_combines_analysis_and_policy_with_real_citations`.
4. **Investigation recommendations named only one product.** Rewritten to report the top three products by defect RATE and the top three by defect COUNT separately (never conflated), cross-referenced against each flagged product's revenue exposure from the Data Analyst Agent. See `tests/test_agents.py::test_investigation_query_identifies_multiple_priority_products`, `test_investigation_query_cross_references_revenue_exposure`.
5. **25 new regression tests added** (130 -> 155) covering all of the above, plus 8 additional unseen policy-question paraphrases and 5 additional unsupported-but-plausible in-domain questions beyond the original test set (discovered during this pass: "returns on sale items after 30 days" and "lost proof of purchase" were being answered with a confident-sounding general clause instead of a flagged partial-support response - two new `UNSUPPORTED_PROBES` entries added to `src/rag_answer_composer.py` to handle this "plausible but unsupported detail within a known topic" pattern explicitly).
6. **Inaccurate optional-LLM claim removed.** `src/config.py` previously defined `ENABLE_LLM`/`CHAT_MODEL`/`LLM_TIMEOUT_SECONDS`/`OPENAI_API_KEY`, none of which were ever consumed by any code path - a real, inaccurate claim of optional LLM support. Removed entirely, along with `requirements-llm-optional.txt` and the corresponding `.env.example`/README lines. The system has no LLM/API-key integration anywhere, by design and by preference.
7. **Documentation self-containment and stale paths.** Fixed `index.html` -> `public/index.html` path references throughout docs (the frontend moved during the Vercel deployment fix); fixed README's GitHub/Vercel sections, which still described a "not yet published" state after publishing had actually happened; added an explicit note (this file and `docs/DATA_DICTIONARY.md`) clarifying that the hackathon's own grading-brief/starter-kit files are deliberately excluded from this submission per its own packaging instructions, with every fact from them this project depends on reproduced inline or in the included `outputs/` artefacts.
8. **Evidence correction.** The original `03_Vercel_Deployment.png` and `04_Live_Dashboard.png` were identical screenshots of the same page. Replaced `03_Vercel_Deployment.png` with genuine, distinct deployment-status evidence (real `vercel inspect` output showing deployment ID, Ready status, build duration, and aliases) captured after the final redeploy.

Full regression after all fixes: **155/155 tests passed**, `ruff check` clean, pipeline re-run twice with byte-identical output, clean-room ZIP extraction re-verified.

## 11. GitHub Actions runner-dispatch investigation and eventual resolution

After the corrections above, `.github/workflows/ci.yml`'s job remained `queued` with `runner_id: null` across every push to `main` - never picked up by a GitHub-hosted `ubuntu-latest` runner. This section documents the full, evidence-based investigation of that blocker, since it could not be resolved within this session.

**Ruled out, with evidence (all via `gh api`):**
- GitHub platform outage - `githubstatus.com` showed all systems/Actions operational throughout.
- Repo/workflow misconfiguration - repo not disabled/archived; workflow `state: "active"`; `actions/permissions` → `enabled: true, allowed_actions: "all"`.
- Organization policy - zero org memberships on this personal account.
- Self-hosted runner misconfiguration - none registered, none expected for the standard path.
- Stuck/concurrent jobs holding a slot - prior runs cleanly `completed/cancelled`.
- API rate limiting - `4991/5000` remaining throughout.
- Malformed trigger/actor - `event: "push"`, `actor`/`triggering_actor` both correctly `areehamaqbool95-coder`.
- Account-visible restriction - the account owner personally inspected the Actions run page, Billing settings, and account security pages in her own authenticated browser session and found no verification prompt, payment restriction, or account warning. GitHub Free is active, email verified.

**Self-hosted runner test (this session, per the account owner's explicit direction, advisor-reviewed beforehand):**
A disposable, ephemeral, repository-scoped self-hosted runner was registered and run as a Docker container (`mcr.microsoft.com/playwright/python:v1.49.0-noble`) on the local development machine, specifically to test whether the blocker was about *hosted-runner allocation* specifically or something broader:
- Registration token obtained via `POST /repos/.../actions/runners/registration-token` (repo-scoped, short-lived) - no long-lived personal token, no Vercel credentials, and no host files were exposed to the container (no `-v` volume mounts; the workflow's own `actions/checkout` step authenticates with its own short-lived, job-scoped `GITHUB_TOKEN` provided by the Actions service at execution time, not any credential from this machine).
- Runner registered successfully, connected to GitHub, and reported **`status: online`, `busy: false`** - confirming self-hosted runner registration is **not** restricted on this account.
- A separate, `workflow_dispatch`-only temporary workflow (`ci-temp-selfhosted.yml`, never triggered by `push`, so it could not interfere with the standard `ci.yml` path) was dispatched against this runner.
- **The job was never assigned to the runner either** - it sat `queued` with a perfectly label-matched, idle, online runner available for over 5 minutes, identical to the hosted-runner symptom.

**Conclusion**: this decisively shows the blocker is not about *runner availability or type* - it is at GitHub's job-**dispatch** layer for this specific repository/account, upstream of both hosted and self-hosted runner assignment. No runner this session could register (self-hosted or otherwise) can route around a dispatch-layer block. This is consistent with a silent, account-level Actions review/abuse-prevention flag that does not surface any user-facing banner - a known category of GitHub issue whose only documented resolution path is a GitHub Support ticket (support.github.com, free), not a configuration change available to the repository owner or an automated session.

**Cleanup performed**: workflow run cancelled; runner explicitly deregistered via `DELETE /repos/.../actions/runners/{id}` and confirmed removed (`total_count: 0`); Docker container stopped and removed; the large container image removed to reclaim disk space; temporary log files deleted; the temporary workflow file removed from the repository (standard `ci.yml` was never modified and remains the only CI workflow). No application source, test, or deployment was changed by this investigation.

**Resolution**: the very next push to `main` after this cleanup (commit `2c5f73d962483e8f74bf6c0d74439037c064c4ec`, documenting this section) was picked up by a standard GitHub-hosted `ubuntu-latest` runner within seconds and completed normally:

- Run [`52812709054`](https://github.com/areehamaqbool95-coder/Pakistan-Retail-AI/actions/runs/52812709054) - **conclusion: `success`**, job `build-test-pipeline` in 2m14s, `head_sha` = `2c5f73d962483e8f74bf6c0d74439037c064c4ec` (confirmed via `gh api repos/.../actions/runs/52812709054`, not just the web UI).
- Runner environment per the job log: `platform linux`, `Linux-7.0.0-1024-azure-x86_64` - a standard Azure-hosted GitHub Actions runner, not the deregistered self-hosted one from the experiment above.
- Pipeline ran twice (determinism check) and the full suite executed: `============================= 155 passed in 27.46s =============================`, matching local results exactly.
- `ruff check`: `All checks passed!` inside the same job.
- Raw evidence was captured for this run and for every subsequent push's run the same way, because this automated session has no authenticated browser/cookie session for the private repo's web UI (the account owner's own browser session used for the manual inspection above was never available to this process, and fabricating one was not an option). Each round superseded the previous one's evidence files rather than accumulating stale copies, so the files actually shipped under `Evidence/verification_logs/` and `Evidence/01_CI_CD_Pipeline.png` correspond to the run on the final commit named in `Submission_Links.md`, not to run `52812709054` specifically - the full log, redacted API response, and the job's own uploaded JUnit XML (independently confirming `tests="155" failures="0" errors="0"`) are all genuine, unedited output from that final run. `01_CI_CD_Pipeline.png` is real `gh` CLI output rendered as an image rather than a literal browser screenshot, for the same no-browser-session reason; its own caption states this.

**Interpretation**: the immediately-preceding run on commit `7f59b8f` (the "add temporary self-hosted workflow" commit) also shows `conclusion: success` once re-checked - job `created_at` `17:58:30Z`, `started_at` `18:23:16Z`, `completed_at` `18:25:15Z` (per `gh api .../jobs`): a genuine **~24m46s queue delay** followed by a normal ~2m execution, not a failure. This means the dispatch-layer condition investigated above was a real, lengthy intermittent delay (consistent with a one-time Actions-eligibility backend check on this account's very first real workflow runs), not a permanent block requiring GitHub Support intervention as initially feared. It resolved on its own without any configuration change, billing action, or account-security change - validating the decision not to escalate, pay for anything, or weaken security in response.

## 12. Final security/privacy/git-history audit and public release

A dedicated final pass audited the entire git history (not just the current working tree) before any decision about repository visibility:

- **Authorship**: `git log --all --format='%an <%ae> | %cn <%ce>'` across all 16 commits returns exactly one identity, `Areeha Maqbool <areehamaqbool95@gmail.com>`, for every author and committer field - confirming the earlier identity-scrub (section 10) left no trace of the original developer's personal email anywhere in history.
- **Secrets**: `git log --all -p` scanned for password/API-key/private-key/cloud-credential patterns (AWS `AKIA...`, GitHub `ghp_`/`gho_`/`github_pat_`, OpenAI `sk-`, Google `AIza...`, Slack `xox...`, PEM private-key headers, etc.) across every diff in every commit. The only hit was the empty `OPENAI_API_KEY=` placeholder line in `.env.example` (added, then removed entirely along with the rest of the unused LLM config - see section 10, item 6) - never a real key. `.env` itself was never committed (`.gitignore`'d from the first commit).
- **Personal data in history**: full-history scans for email addresses, Windows usernames/absolute paths (`QUICK IT SOLUTIONS`, `talal`, `Tilal7`, `C:\Users\...`), phone numbers, and IP addresses found nothing beyond the account owner's own email and software-install paths (e.g. a local JDK path embedded in `pytest_report.html`'s environment metadata) that identify no person.
- **Dataset and knowledge base**: `Hackathon/orders.csv`/`products.csv`/`reviews.csv` contain no customer names, emails, phone numbers, or payment data - only `order_id`/dates/city/`product_id`/units/discount/channel/status, generic product names/categories/prices, and review text keyed by ID. The six `Knowledge_Base/*.txt` policy documents are generic company policy text with no personal data (a `phone` substring match during the scan was "Headphones", a product name - a false positive, not a phone number).
- **Hackathon rules**: `CLAUDE_CODE_MASTER_PROMPT.md` section 7 requires creating/using the repository "with user-approved visibility" and nowhere marks the dataset or brief as confidential; `AUDIT_BASELINE.json` and `START_HERE.txt` contain no visibility or confidentiality instructions either.

Given a clean audit and no rule against it, the account owner was asked directly and explicitly approved changing the repository from private to public (this reverses several earlier, narrower instructions in this session that said not to change visibility while a different problem - the CI dispatch delay - was still being diagnosed; those were about not changing visibility *as a workaround* for that specific blocker, not a standing prohibition). The change was made with `gh repo edit areehamaqbool95-coder/Pakistan-Retail-AI --visibility public --accept-visibility-change-consequences` and confirmed via `gh repo view --json visibility` (`"PUBLIC"`).

**Unauthenticated-access verification** (plain `curl`, no token, no cookies):

```
GET https://github.com/areehamaqbool95-coder/Pakistan-Retail-AI                                    -> HTTP 200
GET https://api.github.com/repos/areehamaqbool95-coder/Pakistan-Retail-AI                          -> HTTP 200, private: false, visibility: public
GET https://github.com/areehamaqbool95-coder/Pakistan-Retail-AI/actions/runs/52821508253            -> HTTP 200
GET https://api.github.com/repos/.../actions/runs/52821508253                                       -> HTTP 200, conclusion: success, head_sha matches final commit
GET https://raw.githubusercontent.com/areehamaqbool95-coder/Pakistan-Retail-AI/main/README.md        -> HTTP 200
```

Because the repository is now genuinely public, `Evidence/01_CI_CD_Pipeline.png` was **recaptured as an actual browser screenshot** of the live Actions run page, taken with Playwright in a brand-new browser context carrying no cookies, auth headers, or storage state - the screenshot itself shows a **"Sign in to view logs"** button, which is GitHub's own proof that the page rendered for a signed-out visitor. This supersedes the earlier rendered-CLI-output version of that file (section 11) and satisfies the master prompt's instruction to capture a real screenshot rather than recreate one, now that doing so no longer requires any credential this automated session doesn't have.

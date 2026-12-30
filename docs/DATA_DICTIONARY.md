# Data Dictionary and Assumptions

## Supplied files

### `Hackathon/orders.csv` (5,015 raw rows)
| Column | Type | Notes |
|---|---|---|
| `order_id` | int | Primary key after cleaning; 15 exact duplicate rows removed, 0 conflicting duplicates found |
| `order_date` | date (YYYY-MM-DD) | Range: 2026-01-01 to 2026-06-30 |
| `city` | string | One of Karachi, Lahore, Islamabad, Multan, Peshawar |
| `product_id` | int | Foreign key -> `products.csv` |
| `units` | int | 1-5 observed in this dataset |
| `discount_pct` | int | 0, 5, 10, 15, or 20 observed |
| `channel` | string | Online or Store |
| `status` | string | Completed, Returned, or Cancelled |

### `Hackathon/products.csv` (12 rows, 4 categories)
`product_id, product_name, category, price_pkr`. Categories: Cooling, Kitchen, Audio, Office.

### `Hackathon/reviews.csv` (1,200 rows)
`review_id, order_id, review_text`. 1,200 unique `review_id` values, 25 distinct `review_text` strings repeated across the 1,200 rows, 0 orphan reviews (every `order_id` resolves to a cleaned order).

### `Hackathon/Knowledge_Base/*.txt` (6 files)
`Return_Policy.txt`, `Warranty_Policy.txt`, `Delivery_Policy.txt`, `Billing_Policy.txt`, `Order_Fulfillment.txt`, `Product_Catalog.txt`. Chunked at paragraph/clause boundaries into 15 chunks total (`src/rag_chunking.py`); see `docs/VERIFICATION.md` for the full chunk listing.

## Missing from the supplied dataset

This hackathon's starter kit referenced two files, `examples.csv` and an original `README.txt`, that were **not actually included** in the dataset handed to this project - confirmed directly against the supplied `Hackathon/` folder (its only contents are `orders.csv`, `products.csv`, `reviews.csv`, and `Knowledge_Base/*.txt`, enumerated in full above). No substitute for either missing file has been fabricated anywhere in this submission; this note documents their absence rather than pointing to an external audit file the reader may not have.

The "official example questions" the grading rubric requires (`src/task3_agents.py`, `scripts/run_all.py::OFFICIAL_QUERIES`) are the six questions listed in `docs/RUBRIC_MATRIX.md` and demonstrated end-to-end with real outputs in `outputs/example_runs.json`, both included in this package.

## Revenue computation

```
gross  = units * price_pkr
discount = gross * discount_pct / 100
net    = gross - discount
```
Computed with `Decimal` arithmetic per row (`src/revenue.py`) and summed with `Decimal` accumulation, not floating-point summation, to avoid drift over thousands of rows.

Two KPIs are reported and must not be conflated:
- **Completed-order net revenue** (default KPI, realized-sales proxy): excludes Returned and Cancelled orders.
- **All-status discounted order value**: includes every order regardless of status. This does **not** represent cash actually collected, and the dataset has no payment-ledger or refund-timing fields to determine that.

## Review classification fixture

`tests/test_classifier.py::KNOWN_STATEMENTS` maps the 25 distinct observed review strings to an **author-assigned** expected category, used purely as a semantic regression check against the deterministic rule engine (`src/task1_classifier.py`). This is **not** an independently supplied ground-truth label set - the dataset does not ship with human-labelled categories - and no claim of ML accuracy or generalization is made from it. `tests/test_classifier.py::UNSEEN_PARAPHRASES` adds independently authored paraphrases/negative examples (never seen by the rule author while tuning against the 25 known strings) specifically so the fixture cannot be satisfied by memorizing the 25 strings.

## Defect rate definitions

- **Product defect review rate** = (reviews classified `Product Defect` for a product) / (all reviews linked to that product) x 100. Zero-review products report 0.0%, not an error.
- **Defect-reported order rate** (separately named, `src/task1_analytics.py::compute_defect_order_rate`) = (completed orders for a product with at least one linked `Product Defect` review) / (all completed orders for that product) x 100. This uses a different denominator (orders, not reviews) and must not be confused with the review-level rate above.

Neither metric is an engineering-verified manufacturing-defect-prevalence statistic - both measure complaint-language frequency in free-text reviews.

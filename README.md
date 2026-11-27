# ===== MAIN VERSION =====
# Digikala AI Shopping Assistant — Part 1
## Data understanding, preprocessing, quality audits and EDA

Final project for **Quera AI Bootcamp — Cohort 13**.

This folder contains the team's merged Part-1 pipeline. It prepares the Digikala products and user-review data for the later LLM shopping assistant, product comparison, review-grounded Q&A, category analytics and recommendation-status classifier.

> **Important:** the notebook has been statically checked and the raw CSV files supplied with this task were profiled. A full DuckDB + PyArrow end-to-end execution has **not** been run in this environment because those packages were unavailable offline. Run the smoke test and then the full pipeline on a machine with the dependencies installed before treating the outputs as final.

---

## 1. Files in this repository

```text
Digikala_Part1/
├── Final_Merged_Project.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── tests/
    ├── test_notebook_static.py
    └── test_preprocessing_helpers.py
```

The two raw CSVs are deliberately **not** included in this Git repository. Put them in `data/` locally:

```text
data/
├── digikala-products.csv
└── digikala-comments.csv
```

The supplied `Project 3.zip` contains these two files. Extract them into the `data/` folder without renaming the CSVs.

Dataset: [`RadeAI/Digikala_comments_products`](https://huggingface.co/datasets/RadeAI/Digikala_comments_products)

Pinned revision from the project brief:

`89c3133b169c8d3793db8834f56f32fee33d9db0`

The currency unit is not documented in the source data; price values are therefore reported in the dataset's source unit.

---

## 2. What Part 1 does

1. Reads both large CSVs incrementally with Pandas chunks.
2. Normalises Persian/Arabic text without removing negation or half-spaces.
3. Writes prepared data to Parquet.
4. Globally removes exact duplicate product rows **before** computing product-level representative prices.
5. Consolidates each product id to one row while preserving seller/price offers and raw-row audit counts.
6. Globally removes exact duplicate review rows while retaining reviews whose source `id` repeats but whose content differs.
7. Adds a stable `review_record_key` fingerprint so each retained review row can be referenced independently of a repeated source review id.
8. Builds DuckDB tables/views, including `products_clean`, `product_offers`, `comments_clean` and `joined_reviews`.
9. Runs quality checks, duplicate/conflict audits, join checks and EDA.
10. Exports summary CSVs and four PNG figures.

### Pipeline overview

```text
Raw CSVs
   │
   ▼
Chunked Pandas preprocessing
   │
   ▼
Prepared Parquet files
   │
   ├── Products: global exact-row deduplication
   │       │
   │       ├── products_deduplicated.parquet
   │       ├── products_clean.parquet (one row per product id)
   │       └── product_offers.parquet
   │
   └── Reviews: global exact-row deduplication
           │
           └── comments_clean.parquet + review_record_key
                         │
                         ▼
                 DuckDB joined_reviews view
                         │
                         ▼
                 Quality audits, EDA tables and figures
```

---

## 3. Data profile from the supplied CSV files

The following counts were checked against the two CSVs supplied with this task. Product exact-duplicate counts are calculated after the notebook's light text normalisation; the raw comment statistics below are before global review deduplication unless explicitly stated.

### Products

| Metric | Observed value |
|---|---:|
| Raw product/offer rows | 1,283,496 |
| Exact duplicate rows removed | 323,129 |
| Rows after exact-row deduplication | 960,367 |
| Unique product ids | 948,352 |
| Products with multiple distinct rows/offers | 11,785 |
| Products with multiple sellers | 3,994 |
| Products with conflicting positive prices | 8,254 |
| Products with at least one non-positive offer | 198 |
| Products with no positive offer at all | 156 |
| Products with both positive and non-positive offers | 42 |
| Products with a positive price | 948,196 |
| Median of per-product minimum positive prices | 1,700,000 |

Removing exact duplicate product rows changes the representative median offer price for **2,332 products**. The overall median across product-level representative prices remains 1,700,000, but that does not mean the duplicate rows are harmless.

The pipeline keeps these product price concepts distinct:

- `Price`: median of positive prices among globally deduplicated source rows for that product.
- `Price_min_observed`: minimum positive observed offer for that product.
- `Price_max_observed`: maximum positive observed offer for that product.
- `product_offers`: distinct `(id, Seller, Price)` combinations, retaining seller-level differences.

`product_source_rows` counts source rows before exact-row deduplication. `product_distinct_rows` counts rows after exact-row deduplication. `product_exact_duplicate_rows` is the difference.

### Reviews

| Metric | Observed value |
|---|---:|
| Raw review rows | 6,156,289 |
| Missing `title` | 2,865,062 |
| Missing `body` | 637 |
| Missing `recommendation_status` | 894,426 |
| Missing `advantages` | 5,448,084 |
| Missing `disadvantages` | 5,744,017 |
| Missing `seller_title` / `seller_code` | 302,181 each |
| Missing `true_to_size_rate` | 6,065,516 |
| Distinct product ids referenced by reviews | 331,599 |
| Referenced product ids not found in products | 0 |

Raw recommendation-label distribution:

| Label | Rows | Share of all raw reviews |
|---|---:|---:|
| `recommended` | 4,162,839 | 67.62% |
| `not_recommended` | 504,903 | 8.20% |
| `no_idea` | 594,121 | 9.65% |
| Missing | 894,426 | 14.53% |

Review `rate` is different from product `Rate`:

- `rate` values from 1 to 5 are valid numeric review scores.
- `rate = 0` occurs 529,098 times in the raw file and is treated as **no score** in numeric rating summaries.
- One raw review score is outside the 0–5 range (2500); it is flagged, not deleted.
- The score-frequency chart still shows zero as its own raw value; only numeric averages/quantiles exclude zero and out-of-range values.

All 331,599 distinct product ids referenced by the raw reviews were found in the product file (100% id coverage).

---

## 4. Data-handling rules

- Only exact full-row duplicates are removed. Rows sharing an id but differing in source fields are retained and audited.
- Exact product duplicates are removed globally before calculating the product's median positive offer price.
- Seller/price differences are preserved in `product_offers`.
- Missing `recommendation_status` is not relabelled as `no_idea`.
- `rate = 0` is treated as no numeric score; values outside 0–5 are flagged.
- Product `Rate` (0–100) is not mixed with review `rate` (0–5).
- `Rate_usable` is available only when `Rate_cnt > 0` and the source `Rate` exists.
- `min_price_last_month = 0` means no recorded price history and becomes NULL.
- `متفرقه` is a real brand value, not a missing value.
- Persian text normalisation uses Unicode NFC, Arabic-to-Persian letter mapping, digit unification, tatweel/diacritic/direction-mark removal and whitespace normalisation. ZWNJ is preserved.
- Pros/cons are flattened to `advantages_text` and `disadvantages_text`; original columns are retained.
- Review rows with repeated source ids are not collapsed unless every source field is identical. Use `review_record_key`, not `id` alone, as the row-level evidence key.
- Outliers are flagged for inspection, not automatically deleted.
- The join is always made against `products_clean` (one row per product id), never the offer-level or raw product data.

---

## 5. Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

The Persian chart-label dependencies `arabic-reshaper` and `python-bidi` are included as required packages so category labels render in the correct direction. `seaborn` is optional and used only for a decorative KDE overlay.

---

## 6. Configure data paths

By default, the notebook expects:

```text
project/
├── Final_Merged_Project.ipynb
├── data/
│   ├── digikala-products.csv
│   └── digikala-comments.csv
└── processed_full/       # created automatically
```

Optional environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `DIGIKALA_DATA_DIR` | Folder containing both CSV files | `data` |
| `DIGIKALA_PRODUCTS_CSV` | Explicit products CSV path | `data/digikala-products.csv` |
| `DIGIKALA_COMMENTS_CSV` | Explicit comments CSV path | `data/digikala-comments.csv` |
| `DIGIKALA_OUTPUT_DIR` | Output directory | `processed_full` |
| `DIGIKALA_MAX_ROWS` | Read at most N rows from each CSV (smoke test) | Unset = full files |

The main tunable constants are in the first configuration cell: `CHUNK_SIZE`, `DUCKDB_MEMORY_LIMIT`, `DUCKDB_THREADS`, minimum-support thresholds and optional switches.

For machines with limited RAM, reduce `CHUNK_SIZE` to 25,000–50,000 and lower `DUCKDB_MEMORY_LIMIT`. Keep several GB of free disk space for Parquet files and DuckDB temporary spill files.

---

## 7. Run the notebook

### First: smoke test

Use a separate output directory so a small test run cannot overwrite any existing full-data outputs.

**Windows PowerShell:**

```powershell
$env:DIGIKALA_MAX_ROWS = "50000"
$env:DIGIKALA_OUTPUT_DIR = "processed_smoke"
jupyter nbconvert --to notebook --execute Final_Merged_Project.ipynb --output smoke_executed.ipynb
```

**macOS / Linux:**

```bash
DIGIKALA_MAX_ROWS=50000 DIGIKALA_OUTPUT_DIR=processed_smoke \
jupyter nbconvert --to notebook --execute Final_Merged_Project.ipynb --output smoke_executed.ipynb
```

A smoke test checks the pipeline wiring and code paths; it does not validate full-data statistics.

### Then: full run

Unset `DIGIKALA_MAX_ROWS`, set the output directory to `processed_full`, and execute all cells from a fresh kernel.

**Windows PowerShell:**

```powershell
Remove-Item Env:DIGIKALA_MAX_ROWS -ErrorAction SilentlyContinue
$env:DIGIKALA_OUTPUT_DIR = "processed_full"
jupyter nbconvert --to notebook --execute Final_Merged_Project.ipynb --output full_executed.ipynb
```

**macOS / Linux:**

```bash
env -u DIGIKALA_MAX_ROWS DIGIKALA_OUTPUT_DIR=processed_full \
jupyter nbconvert --to notebook --execute Final_Merged_Project.ipynb --output full_executed.ipynb
```

Or open the notebook in JupyterLab / VS Code and choose **Restart Kernel and Run All Cells**.

---

## 8. Outputs

The notebook creates `processed_full/` (or the configured output directory):

| Output | Purpose |
|---|---|
| `products_prepared.parquet` | Chunk-preprocessed product/offer rows |
| `products_deduplicated.parquet` | Globally exact-deduplicated product rows |
| `products_clean.parquet` | One consolidated row per product id |
| `product_offers.parquet` | Distinct seller/price offers |
| `comments_prepared.parquet` | Chunk-preprocessed review rows |
| `comments_clean.parquet` | Globally exact-deduplicated reviews plus `review_record_key` |
| `digikala_analysis.duckdb` | DuckDB database with the main views |
| `*.csv` | Missingness, duplicate/conflict, join and EDA summaries |
| `figures/*.png` | Top categories, price, product rating and recommendation-label figures |

DuckDB views:

- `products_clean`
- `product_offers`
- `comments_clean`
- `joined_reviews`

Example downstream access:

```python
import duckdb

con = duckdb.connect("processed_full/digikala_analysis.duckdb", read_only=True)

products = con.sql("""
    SELECT id, title_fa, Brand, Price, Price_min_observed, Rate_usable
    FROM products_clean
    LIMIT 10
""").df()

evidence = con.sql("""
    SELECT review_record_key, id, product_id, review_text, recommendation_status
    FROM joined_reviews
    WHERE product_id = 252058
    LIMIT 20
""").df()
```

---

## 9. Tests and validation

Run the lightweight notebook/helper tests:

```bash
python -m unittest discover -s tests -v
```

These tests validate:
- Python syntax in every notebook code cell.
- Persian text and recommendation-label normalisation.
- Pros/cons list/dict flattening.
- Jalali date parsing and conversion.
- Review preprocessing and the zero/out-of-range score flags.

<<<<<<< HEAD
- Nima
- Amin
- Hirad
- Arshia
- Pourya
- Mohammad Hossein
=======
They do **not** replace the smoke test or full-data execution.
>>>>>>> origin/nima

The notebook also contains runtime assertions for:
- one row per product id in `products_clean`;
- no review loss or join inflation in `joined_reviews`;
- unique `review_record_key` values;
- exact deduplication never increasing the number of rows.

<<<<<<< HEAD
- `main` — stable, production-ready code
- `develop` — integration branch for ongoing work
- `nima`, `amin`, `hirad`, `arshia`, `pourya`, `Mohammad Hossein` — individual feature branches, branched
  off `develop`, merged back via PR

## License

TODO
=======
---

## 10. Known limitations

- The representative `Price` is a median of observed positive offers, not a live price. The source currency unit is undocumented.
- `Price_min_observed` is the minimum positive offer, not necessarily the current cheapest purchasable offer.
- `Seller` in `products_clean` is one representative value; use `product_offers` for seller-level analysis.
- `mode()` ties can have more than one valid representative value; conflict counts are retained for audit.
- Review ids can repeat. `review_record_key` is a deterministic MD5 fingerprint of all original review fields after normalisation and exact-row deduplication; the notebook asserts uniqueness within the resulting dataset.
- Duplicate review texts are not removed because labels or other metadata may differ.
- Persian normalisation is intentionally light. Stemming, stop-word removal, ZWNJ unification and semantic deduplication are left for later experiments.
- Category/brand comparisons are descriptive, not causal, and should be interpreted with the displayed support counts.
- The Jalali converter is validated for the date range present in this dataset; use a calendar library if applying it to dates outside that range.
- The full pipeline still needs to be executed on the team's machine with DuckDB and PyArrow installed.

---

## 11. Team contribution notes

The merged notebook incorporates the submitted work from Hirad, Nima, Arshia and Pourya. No separate implementation files from Amin were present in the merge archive. Please update this section if additional work is supplied.

## License

No license was specified in the source project. Add one only if the team intends to publish the repository publicly.
>>>>>>> origin/nima

# ===== INCOMING VERSION =====


# Digikala Review Intelligence Dashboard

An English-language Streamlit dashboard for visualizing the Digikala Persian customer-review classification experiments completed so far.

## Dashboard sections

- Project overview and reference-bank composition
- Visual comparison of E5 + FAISS Top-5/15/25, GPT-5 mini, Hybrid, and historical Gemini RAG results
- Class-wise F1 charts and selectable confusion matrices
- Hybrid decision routing, model agreement, and correctness breakdown
- Initial dataset duplicate/conflict audit and final reference-bank audit
- `no_idea` exclusive and contrastive vocabulary analysis
- Embedding runtime, FAISS search time, GPT-5 mini latency, and token usage

The interface, navigation, chart titles, captions, and explanations are in English. Persian phrases are retained only where they are original terms extracted from the Persian review dataset.

## Run locally

From this directory:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Important evaluation note

The best reported Hybrid Macro F1 (76.78%) is from a 30-sample validation experiment. It is not yet an independent 3,000-sample Hybrid test result. The current independent 3,000-sample result is E5 + FAISS Top-25 with Macro F1 72.49%.

The dashboard displays experiment snapshots recorded during development. It does not call the model API and does not require an API key.

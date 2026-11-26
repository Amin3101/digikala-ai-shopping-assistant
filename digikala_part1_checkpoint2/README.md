# Digikala — Sections 1 and 2

Section 1 is a streaming, memory-bounded CSV quality pipeline. Section 2 is a Persian shopping assistant with hybrid search, grounded QA, product comparison, manager analytics, an external verifier, and an optional budget-capped LLM.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-part2.txt
```

Python >= 3.10 is required. The assistant uses SQLite FTS5; the recommendation evaluation uses scikit-learn.

## Section 1: data quality

Paths are supplied through environment variables or CLI flags.

```bash
export DIGIKALA_COMMENTS_CSV=/path/to/digikala-comments.csv
export DIGIKALA_PRODUCTS_CSV=/path/to/digikala-products.csv
python3 src/data_pipeline.py verify
python3 src/data_pipeline.py run --mode smoke
python3 src/data_pipeline.py run --mode full --workdir work/assistant_full
```

Useful flags: `--workdir`, `--limit N`, `--stages ingest,profile,relations`, `--min-free-gb`, `--verify-sha`, `--force`, and `--fast-unsafe`. The last option disables journal/sync protections and can corrupt the database after a crash.

Raw CSV fields are stored as untouched TEXT. Ingestion uses a staging table and only swaps it in after success. Checkpoints live under `<workdir>/checkpoints_<mode>/`.

## Section 2: build the assistant

Build canonical product/comment tables, aspects, analytics caches, and FTS indexes.

```bash
python3 scripts/build_assistant.py --db work/smoke.sqlite
python3 scripts/build_assistant.py --db work/assistant_full/digikala.sqlite
```

Canonical identity is `MIN(rowid)` per product/comment `id`. Evidence uses the canonical comment SQLite `rowid`. Re-run the build after changing raw data; schema-version metadata makes normal CLI startup reuse the existing indexes without full-table recounts.

### Deterministic CLI

```bash
export DIGIKALA_DB=./work/assistant_full/digikala.sqlite
python3 -m src.assistant.cli --no-llm "کیف لوازم آرایش زنانه مدل N36"
python3 -m src.assistant.cli --no-llm "کیف لوازم آرایش زنانه مدل N36 چه ایرادهایی دارد؟"
python3 -m src.assistant.cli --no-llm "مقایسه کیف لوازم آرایش زنانه مدل N36 و BG01"
python3 -m src.assistant.cli --no-llm "پرتکرارترین شکایت لوازم آرایش"
```

Explicit modes are also available: `--product ID`, `--compare ID ID`, and `--category CATEGORY`.

### Optional real LLM

The LLM only synthesizes retrieved SQL/FTS evidence. It cannot invent missing facts: citations, evidence ownership, and statistics are checked after generation, and invalid output falls back to the deterministic answer.

```bash
export QBC13_API_KEY="your-key"
export QBC13_MODEL="gpt-4o-mini"
# Optional: export QBC13_BASE_URL="https://your-compatible-endpoint/v1"
python3 -m src.assistant.cli "کیف لوازم آرایش زنانه مدل N36 چه ایرادهایی دارد؟"
```

Budget controls:

- hard budget: **$2.00**; stop threshold: **$1.80**;
- 40 calls and 80,000 total tokens;
- 6,000 input / 500 output tokens per call;
- cost is reserved before HTTP and reconciled with reported usage;
- usage and cache are file-locked and atomically written;
- unknown model pricing fails closed unless `QBC13_PRICE_INPUT_PER_1M` and `QBC13_PRICE_OUTPUT_PER_1M` are set.

Never commit the API key. `reports/api_usage.json` contains accounting only.

### Optional free provider

OpenRouter is a compatible alternative. Its documented `liquid/lfm-3-1.7b:free` model can be selected by setting `QBC13_API_KEY` to an OpenRouter key in the environment and using:

```bash
export QBC13_BASE_URL="https://openrouter.ai/api/v1"
export QBC13_MODEL="liquid/lfm-3-1.7b:free"
export QBC13_PRICE_INPUT_PER_1M=0
export QBC13_PRICE_OUTPUT_PER_1M=0
```

The supplied project endpoint was live-tested with `openai/gpt-4o-mini`: a synthetic smoke call and a grounded product QA passed. The grounded result uses only canonical evidence, and evidence ownership, statistics, and citations all verify. Recorded usage is 3 paid calls and $0.0005508; see `reports/live_api_verification.json` and `reports/api_usage.json`.

No live OpenRouter call was made because no `OPENROUTER_API_KEY` was supplied. Free-tier availability and retention policies can change; send only harmless synthetic text when testing a third-party provider.

## Local dashboard

The dependency-free Persian RTL dashboard uses read-only SQLite connections and deterministic tools; it never calls an LLM or exposes API keys.

```bash
python3 -m src.assistant.web --db work/assistant_full/digikala.sqlite --host 127.0.0.1 --port 8501
```

Open `http://127.0.0.1:8501`. Views include full-data overview, product search, grounded QA, product comparison, and category analytics. The local API exposes `/api/health`, `/api/overview`, `/api/categories`, `/api/search`, `/api/qa`, `/api/compare`, and `/api/analytics`.

## Evaluation

```bash
python3 scripts/eval_assistant.py --db work/assistant_full/digikala.sqlite --seed 42
python3 scripts/eval_recommendation.py --db work/assistant_full/digikala.sqlite --sample-size 200000 --seed 42
```

The assistant benchmark uses a deterministic stratified 80/20 split and never feeds gold IDs/categories to the system. The recommendation baseline uses text-only TF-IDF + balanced LinearSVC and a product-grouped split to prevent product leakage.

Current results and limitations are in [reports/evaluation.md](reports/evaluation.md). Machine-readable outputs are in `reports/metrics_assistant.json`, `reports/metrics_recommendation.json`, `reports/metrics.json`, and `reports/confusion_matrices.json`.

## Tests and notebook

```bash
python3 -m unittest discover -s tests -v
```

70 tests cover ingestion, canonicalization, FTS, search, QA, compare, analytics, verification, CLI routing, LLM caching, budget reservations, invalid-citation fallback, Persian/Arabic citation digits, separate structured citation lists, evidence-term separation, polarity/uncertainty regressions, and dashboard HTTP/security behavior.

Open [notebooks/section2_executed.ipynb](notebooks/section2_executed.ipynb) for saved full-database outputs. It uses the full database when present and otherwise falls back to the smoke database.

## Repository contents

Git should contain source, tests, scripts, notebooks, evaluation cases, reports, documentation, requirements, and small checkpoint JSON files. Do not add `work/`, SQLite files, raw CSVs, `.env`, caches, `.git/`, `previous/`, or large archives.

# STATUS — Part 2 (Shopping Assistant)

## Data (FULL)
- products raw 1,283,496; canonical 948,352
- comments raw 6,156,289; canonical 6,153,060
- product_stats 948,352
- comment_aspects 751,216
- fts_products 948,352; fts_comments 6,153,060

## Tests
- 70 tests (unittest discover) pass.
- Browser checks passed for overview, search, QA, compare, analytics, unknown search, irrelevant QA, and duplicate comparison IDs; no console errors.
- Smoke (200k) used for dev; final artifacts and the executed Section 2 notebook use the full DB.

## Dashboard
- Persian RTL dashboard verified at `http://127.0.0.1:8501`.
- Read-only SQLite API; deterministic/no-LLM; no credentials exposed.

## LLM
- Live `openai/gpt-4o-mini` smoke and grounded QA passed through verified TLS.
- Grounded QA on product `10083379`: `llm_used=true`; evidence, stats, and citations all verified.
- Recorded usage: 3 paid calls, 1 cached call, 1,476 tokens, $0.0005508 total; no reserved balance.
- OpenRouter free-tier live test remains unperformed because no OpenRouter key was supplied.

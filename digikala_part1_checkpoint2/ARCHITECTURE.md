# Architecture

## Data flow

```text
raw CSVs -> safe streaming ingest -> SQLite raw TEXT
        -> canonical product/comment IDs -> product_stats
        -> comment_aspects -> category analytics cache
        -> fts_products / fts_comments
        -> search / QA / compare / analytics tools
        -> external verifier -> CLI, local dashboard, or optional LLM synthesis
```

## Canonical model

- Product key: `products.id`; canonical row is `MIN(rowid)` per ID.
- Comment key: `comments.id`; canonical row is `MIN(rowid)` per ID.
- `canonical_comment_ids` maps each canonical comment `rowid` to its product.
- `product_stats` aggregates only canonical comments and stores category-relative price percentiles and recommendation counts.
- Comment evidence is always a canonical SQLite `rowid`, not an array position or external comment ID.

## Retrieval and ranking

- Product search uses FTS5 AND, then OR fallback, with BM25, Wilson lower bound, comment volume, and title overlap.
- SQL `LIKE` is a fallback only; normal FTS hits do not trigger full product scans.
- QA uses product-scoped comment FTS with a 120-row bound, polarity-aware scoring, and exact-token lexical filtering on fallback.
- After product resolution, title tokens are removed from evidence-retrieval terms; a resolved product name must not exclude comments that discuss it without repeating its title.
- Evidence with insufficient text or irrelevant aspect terms causes abstention. Counterfactual wishes count as weaknesses rather than strengths.

## Grounding and verification

- SQL computes facts and statistics; the LLM only rewrites supplied evidence.
- `verifier.py` checks canonical evidence ownership, count invariants, category ownership, and citation allowlists.
- QA, compare, and analytics expose inspectable evidence and verification fields.
- Invalid LLM JSON or citations fall back to deterministic Persian output.

## Local dashboard

`web.py` serves a dependency-free Persian RTL UI and a loopback JSON API. Every request opens SQLite with `mode=ro` and `PRAGMA query_only=ON`; endpoints reuse the deterministic tools with `use_llm=False`. Static assets use an allowlist and a restrictive CSP, while the client inserts all database text through `textContent` rather than `innerHTML`. The overview reads only canonical counts and sanitized report fields, never credentials.

## LLM budget

`llm.py` implements an OpenAI-compatible adapter with environment-only credentials, model tariffs, pre-HTTP reservations, atomic file locking, response caching, and fail-closed unknown pricing. The hard cap is $2 with a $1.80 stop threshold.

## Evaluation

- Assistant: intent-stratified split; real search/resolution/QA/compare/analytics calls; gold values used only for scoring.
- Recommendation: text-only TF-IDF + LinearSVC; grouped split by product; no product aggregate features.
- Outputs are separated into assistant and recommendation reports to prevent accidental overwrites.

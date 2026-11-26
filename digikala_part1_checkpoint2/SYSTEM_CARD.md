# System Card — Section 2 Shopping Assistant

## Purpose

Persian shopping assistant over Digikala products and comments: search, grounded product QA, evidence-backed comparison, and category-level manager analytics.

## Inputs and outputs

- Input: Persian natural-language query or explicit product/category IDs.
- Output: JSON with canonical product/category facts, evidence snippets, citations, and verification status.
- Evidence identity: canonical comment SQLite `rowid`.

## Data scope

- 948,352 canonical products.
- 6,153,060 canonical comments.
- 751,216 canonical comment-aspect assignments.
- Full SQLite `quick_check`: `ok`.

## Models and guarantees

- Retrieval and statistics: deterministic SQLite/FTS5.
- Optional language model: OpenAI-compatible API through `QBC13_API_KEY`.
- The LLM cannot bypass citation/evidence verification.
- Budget: $2 hard cap, $1.80 stop threshold, 40 calls, 80,000 tokens.
- Unknown pricing fails closed.

## Evaluation

- Assistant functional test: 12 cases; intent Macro-F1 1.0; Search Recall@5 1.0; grounded-answer positive F1 1.0.
- Recommendation text baseline: Macro-F1 0.6586 on 38,835 held-out comments from unseen products.
- 70 automated tests pass; dashboard browser checks report no console errors.
- Live `openai/gpt-4o-mini` smoke and grounded QA passed; recorded cost is $0.0005508.

## Limitations

- Assistant benchmark is small and template-derived, not an independent human evaluation.
- Recommendation labels are dataset statuses, not fresh human annotations; the model is not calibrated.
- Live API verification covers one smoke call and one product QA, not broad conversational quality.
- Aspect extraction is lexicon-based and Persian/domain-specific.
- Raw data and SQLite databases are intentionally excluded from Git.

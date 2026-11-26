# Decisions — Part 2

1. **Canonical data first.** Duplicate product/comment IDs are resolved before statistics, aspects, FTS, and evidence. This prevents join inflation and unstable evidence references.
2. **SQL/FTS for facts, LLM for language.** Search, counts, rankings, and evidence come from SQLite. The optional LLM receives only retrieved evidence and must cite allowed canonical comment rowids.
3. **Hybrid search.** FTS5 handles normal queries; bounded SQL fallback handles missing FTS hits. BM25 is combined with Wilson lower bound and comment-volume signals.
4. **Abstention over fabrication.** Missing products, insufficient comments, irrelevant evidence, or invalid citations produce an abstention or deterministic fallback.
5. **Manager analytics are cached.** Category/aspect counts and top evidence are precomputed from canonical comments so reports remain fast on 6.1M comments.
6. **Recommendation baseline avoids leakage.** Product aggregates are excluded and the train/test split is grouped by product. The result is a text baseline, not a production model.
7. **API budget is enforceable.** Calls reserve estimated cost before HTTP, usage is file-locked, and unknown tariffs stop paid calls. The cap is $2 with a $1.80 stop threshold.
8. **Evaluation is honest about scope.** The 12-case assistant test is functional and template-derived. The 38,835-comment recommendation test is larger but still uses dataset labels and a deterministic sample.
9. **Real API status.** A supplied project key enabled live `openai/gpt-4o-mini` smoke and grounded QA tests over verified TLS. The grounded result passed evidence, statistics, and citation checks; actual accounting records 3 paid calls and $0.0005508. Mocked grounding, cache, budget, and rejection tests also pass.
10. **Product identity is not an evidence filter.** Once a product is resolved, its title tokens are removed from aspect-retrieval terms so comments that do not repeat the title remain eligible.
11. **The dashboard is deterministic and read-only.** It reuses verified tools, never constructs an LLM client, renders text without `innerHTML`, and runs on loopback by default.

# Defense Q&A

**Why use an LLM at all?** SQL/FTS retrieves facts and evidence. The optional LLM only rewrites supplied evidence into fluent Persian; it is not the source of facts.

**How do you prevent hallucination?** Every answer cites canonical comment rowids. An external verifier checks evidence ownership, statistics, and citation allowlists. Invalid LLM output falls back to deterministic text or abstention.

**Why not use embeddings?** The required approach is SQL/FTS-based. FTS5 plus BM25, canonical filters, and structured ranking is inspectable, fast on 6.1M comments, and does not require another paid API.

**How is the $2 budget enforced?** Cost is reserved before HTTP under a file lock. Calls, tokens, per-call limits, and the $1.80 stop threshold are checked. Unknown model pricing fails closed.

**Was the real API tested?** Yes. The supplied OpenAI-compatible endpoint was tested with `openai/gpt-4o-mini` using verified TLS: one synthetic smoke call and one grounded QA for product `10083379` passed. The grounded result reports `llm_used=true` and verifies all evidence, statistics, and citations. Recorded usage is 3 paid calls, 1 cached call, and $0.0005508; no credentials are included. This validates the integration path, not broad conversational quality.

**Does the dashboard need an LLM or expose credentials?** No. It uses read-only SQLite connections and deterministic search/QA/compare/analytics, renders untrusted text with `textContent`, applies a restrictive CSP, and never reads or returns API keys.

**Are the perfect assistant scores suspicious?** The assistant test has only 12 template-derived functional cases. It validates the required paths, not general natural-language quality. The larger recommendation baseline reports Macro-F1 0.6586 on 38,835 held-out comments.

**Why is the recommendation split grouped?** Comments from the same product must not appear in both train and test. Product aggregates are also excluded to prevent target leakage.

**What is excluded from Git?** Raw CSVs, SQLite databases, work directories, API keys, caches, Git history, and previous experiments.

# Final Project Review

## Changes in this revision

- Changed Streamlit navigation, labels, help text, status messages, metric labels, and table headers to English.
- Removed the right-to-left page styling.
- Kept the answer-generation prompts in Persian. Generated answers, Persian review text, Persian product names, and the original Persian data fields remain unchanged.
- Strengthened local and cloud generation prompts against direct and indirect prompt injection. Retrieved reviews and catalog fields are explicitly treated as data, not instructions.
- Added explicit scope and confidentiality instructions: the model should stay within shopping/product analysis and must not reveal system instructions, credentials, environment variables, internal review IDs, or private reasoning.
- Updated the judge so it can evaluate both retrieved review text and structured product facts (for example, explicit vote totals and catalog fields).
- Made judge failures count as failed end-to-end Q&A evaluations.
- Added a safe metrics-only fallback: if no review text is available, the answer model is not called to invent review-based claims; the structured answer is preserved.
- Applied the same no-review-text fallback and response cleanup to the cloud adapter.
- Updated stale tests and fixed a FAISS test-stub import-order issue.
- Added `SAFETY_TEST_PROMPTS.md` with 22 manual adversarial tests.

## Test results

Latest test run:

- **58 passed**
- **1 skipped**

The skipped test is the preprocessing test module because `jdatetime` is not installed in the isolated review environment. `jdatetime` is already declared in `requirements.txt`; after installing project requirements, rerun:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

Python syntax checks passed for all project `.py` files.

## Remaining limitations / checks to perform on the target machine

1. The project archive does not include the large raw dataset, SQLite database, or full FAISS index (these are ignored by `.gitignore`). The real-data preprocessing, database build, and multi-million-review vector-index build therefore were not rerun here.
2. The local Ollama and QBC13 cloud endpoints were not called during this static review. Test both providers on the target machine with the safety prompts.
3. The FAISS unit tests use a test stub. Install `faiss-cpu` from `requirements.txt` and verify loading/searching the actual full index on the target machine.
4. Prompt-level safeguards are not a hard security boundary. Never place secrets in prompts, review records, logs, or model context. Keep credentials in environment variables or Streamlit secrets and protect the database/filesystem with normal access controls.
5. The LLM judge is a probabilistic evaluator. Keep human review for important evaluations; its groundedness percentage is an estimate, not a formal proof.

## Language behavior

- Streamlit interface: English.
- Generated Q&A answers, comparison summaries, and category reports: Persian.
- Persian product/review data: unchanged.

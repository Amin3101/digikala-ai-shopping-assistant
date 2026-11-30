# Part 3 Dashboard Setup

1. Keep the existing Part 2 files and database setup unchanged.
2. Copy the `part3/outputs/rag` artifacts from the Part 3 project into the expected project layout, or set `PART3_RAG_DIR` to the existing artifact directory.
3. Set `QBC13_API_KEY` in PowerShell, or enter it in the dashboard sidebar.
4. Install dependencies with `python -m pip install -r requirements.txt`.
5. Run `python -m streamlit run app.py` from this project directory.
6. Open **Part 3 Classifier → Live Classifier → Load Part 3 classifier**.
7. Paste a customer review and click **Classify review**.

The Part 3 runtime loads the existing `rag_reference_bank.parquet`, `rag_faiss_e5.index`, `best_retrieval_config.json`, and `system_prompt.txt`. It does not retrain the embedding model or rebuild FAISS at dashboard startup. The SQLite runtime cache is created automatically under `v2_gpt5mini/runtime/`.

The dashboard keeps the historical evaluation sample sizes visible. The 30-review GPT/Hybrid experiment is exploratory; the 3,000-review test results belong to retrieval-only evaluation and are not an evaluation of the GPT Hybrid pipeline.


## Additional dashboard sections

- `Part 1 — Data Overview` is rendered by `src/project_overview.py` using the EDA snapshot from `references/part1_data_overview_source.ipynb`.
- `Part 3 → Team Alternative Approaches` displays the team's Incremental Linear SVM and Rate + RAG experiments as reference methods only.
- The active Part 3 Live Classifier remains the project's own E5 + FAISS + GPT-5 mini Hybrid implementation. The alternative methods are not loaded into the live runtime.
- If `processed/assistant.db` is absent, the Part 2 database-dependent buttons are disabled, but Part 1 and Part 3 dashboard sections remain accessible.

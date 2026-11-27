# Model and Persian QA upgrade

## Local LLM

The app now defaults to `qwen3.5:4b` unless `SHOP_MODEL` is set. Install and run:

```powershell
ollama pull qwen3.5:4b
$env:SHOP_MODEL = "qwen3.5:4b"
$env:SHOP_BASE = "http://localhost:11434/v1"
$env:SHOP_ANSWER_MAX_TOKENS = "900"
streamlit run app.py
```

If the tag is unavailable in your Ollama version, check `ollama list` and set `SHOP_MODEL` to a tag actually installed.

## Embeddings

The existing full FAISS index was built with `intfloat/multilingual-e5-small`, so this remains the default. The model is configurable through `SHOP_EMBEDDING_MODEL`, and the loader now refuses to query an index built with a different model. This prevents silently mixing incompatible vector spaces.

To evaluate another model, build a separate full index in a new directory, verify coverage and retrieval metrics, and only then switch the app. Do not overwrite `processed/embeddings_full` before the new index passes evaluation. Example configuration for a future rebuild:

```powershell
$env:SHOP_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
$env:SHOP_VECTOR_INDEX_DIR = "processed/embeddings_e5_base"
```

A 6.15-million-review index must be rebuilt completely when the embedding model changes.

## Changes in this patch

- More natural, explanatory Persian answers (normally 4–7 sentences, based on evidence volume).
- Raw review IDs are no longer sent to the LLM or appended to answer prose.
- IDs remain in the evidence table for traceability and are explained as database review IDs, not product IDs.
- Structured LLM output is validated; malformed/empty output falls back to the deterministic answer through the app's existing warning handling.
- LLM is enabled by default but can be disabled in the sidebar.
- Product-search SQLite connections are closed after each search.
- Embedding model configuration is explicit and protected against index/model mismatch.

## One-command Windows launch

From PowerShell, run `\.\RUN_APP.ps1` from the project directory. The script sets the LLM, the existing compatible embedding model, the full FAISS index path, and UTF-8 output before starting Streamlit.

The official Ollama library currently lists `qwen3.5:4b` at about 3.3–4.0 GB. On an 8 GB laptop GPU, keep the context length moderate and inspect `ollama ps` to see whether layers are offloaded to CPU. Model download size is not the same as total runtime VRAM use.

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

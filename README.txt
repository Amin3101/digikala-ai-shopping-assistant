# Digikala assistant — LLM fix

## Install

Copy `src/model.py` from this package into your project and overwrite:

`p3_new5\src\model.py`

Keep a backup of your old file first.

## PowerShell configuration

Run these commands from your project root:

```powershell
$env:SHOP_MODEL = "qwen3.5:4b"
$env:SHOP_BASE = "http://localhost:11434/v1"
$env:SHOP_API_KEY = "ollama"
$env:SHOP_LLM_TIMEOUT = "180"
$env:SHOP_ANSWER_MAX_TOKENS = "900"
$env:PYTHONIOENCODING = "utf-8"
```

Make sure Ollama is running and the model exists:

```powershell
ollama list
ollama run qwen3.5:4b "فقط به فارسی پاسخ بده: سلام"
```

## Test the API independently of Streamlit

From the project root:

```powershell
.\.venv\Scripts\python.exe .\test_llm.py
```

A short Persian sentence should be printed. If this fails, the exception will identify the connection/API/model problem.

## Run Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

In the sidebar, enable **استفاده از LLM**. In Q&A, enter a product ID and question.

## What changed

- Sends `reasoning_effort: "none"` to Ollama's OpenAI-compatible chat-completions endpoint.
- Uses non-streaming requests, so Streamlit receives the complete response.
- Uses only Python's standard library for HTTP; no new package is required.
- Raises clear errors for connection failures, HTTP errors, timeouts, and empty model responses.
- Keeps the retrieved evidence and adds the generated Persian answer under `پاسخ`.
- `plan()` intentionally passes the original Persian query through unchanged, avoiding an unnecessary planner call that can rewrite retrieval terms.

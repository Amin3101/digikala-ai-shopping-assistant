$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot



$env:SHOP_VECTOR_INDEX_DIR = "processed/embeddings_full"
$env:SHOP_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


$env:SHOP_MODEL = "qwen3.5:4b"
$env:SHOP_BASE = "http://localhost:11434/v1"
$env:SHOP_ANSWER_MAX_TOKENS = "900"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "LLM: $env:SHOP_MODEL"
Write-Host "Embeddings: $env:SHOP_EMBEDDING_MODEL"
Write-Host "Vector index: $env:SHOP_VECTOR_INDEX_DIR"
Write-Host "If the model is not installed, run: ollama pull qwen3.5:4b"

python -m streamlit run app.py

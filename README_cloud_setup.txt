QBC13 Cloud model add-on

1) This replaces app.py and adds src/model_cloud.py. It does NOT modify src/model.py.
2) Install SDK in your existing venv:
   python -m pip install -U openai
3) Recommended key setup in PowerShell:
   $env:QBC13_API_KEY = "YOUR_GROUP_API_KEY"
   streamlit run app.py
   Or enter the key in the password field in Streamlit.
4) Optional persistent local setup: .streamlit/secrets.toml (never commit it):
   QBC13_API_KEY = "YOUR_GROUP_API_KEY"

Select Cloud (QBC13 API) in the sidebar and choose a model. Local (Ollama)
continues to call your existing src/model.py. Retrieval and analytics stay local;
the question and retrieved/aggregated evidence are sent to the selected cloud model.

# Git-ready package

The Git-ready archive is `digikala_section2_git_ready_2026-11-25.zip`. It contains a clean `digikala_part1_checkpoint2/` folder with source, tests, scripts, all three notebooks, evaluation cases, reports, documentation, requirements, small checkpoint JSON files, and the dashboard files `src/assistant/web.py` and `src/assistant/static/{index.html,styles.css,app.js}`. The executed Section 2 notebook contains saved full-database outputs.

It intentionally excludes:

- `.git/` and Git history;
- `work/`, SQLite files, WAL/SHM files;
- raw CSVs and large archives;
- `.env*`, API keys, credentials;
- `__pycache__/`, `.ipynb_checkpoints/`, `.mpl/`, `.ipython/`;
- `previous/` and lock/cache files.

## After extracting

```bash
cd digikala_part1_checkpoint2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-part2.txt
python3 -m unittest discover -s tests -v
git init
git add .
git status
```

Before committing, confirm that `git status` contains no CSV, SQLite, `.env`, cache, or `work/` files. Database-dependent tests skip the smoke integration cases when `work/smoke.sqlite` is absent; rebuild it using the README instructions.

The dashboard needs no extra dependency. After building a database, run `python3 -m src.assistant.web --db work/assistant_full/digikala.sqlite --host 127.0.0.1 --port 8501` and open `http://127.0.0.1:8501`.

Create a commit and push only when you are ready. No commit or push was performed while creating this package.

For live LLM use, set `QBC13_API_KEY` in the environment. Never add it to Git. The archive includes accounting-only `reports/api_usage.json` and credential-free `reports/live_api_verification.json`; the verified live test cost $0.0005508.

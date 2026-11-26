"""Local, deterministic web dashboard for the Digikala assistant."""
import argparse
import json
import os
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlsplit

from .analytics import category_report, resolve_category
from .compare import compare
from .data_layer import (
    connect,
    ensure_analytics_cache,
    ensure_assistant_schema,
)
from .qa import qa_product
from .search import resolve_product, resolve_products, search

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
CATEGORY_LABELS = {
    "beauty": "لوازم آرایش و زیبایی",
    "clothe": "پوشاک، کیف و اکسسوری",
    "book & stationary & art": "کتاب، لوازم تحریر و هنر",
    "toys and kids": "اسباب‌بازی و کودک",
    "travel": "سفر و چمدان",
    "rural goods": "کالاهای روستایی",
}
USAGE_KEYS = (
    "model",
    "paid_calls",
    "cached_calls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cost_usd",
    "remaining_budget_usd",
    "within_budget",
    "stopped",
)


class BadRequest(ValueError):
    pass


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else default
    except (OSError, ValueError):
        return default


def _query_text(payload, required=True):
    value = payload.get("query")
    if value is None and not required:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise BadRequest("query must be a non-empty string")
    value = value.strip()
    if len(value) > 500:
        raise BadRequest("query is too long")
    return value


def _identifier(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise BadRequest(f"{field} must be a non-empty string")
    return value.strip()


def _positive_limit(value):
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 10:
        raise BadRequest("limit must be an integer between 1 and 10")
    return value


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, db_path, reports_dir):
        self.db_path = Path(db_path).resolve()
        self.reports_dir = Path(reports_dir).resolve()
        self._overview_lock = threading.Lock()
        self._overview_cache = None
        self._overview_at = 0.0
        super().__init__(address, DashboardHandler)

    @contextmanager
    def connection(self):
        uri = f"file:{quote(str(self.db_path), safe='/')}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only=ON")
        try:
            yield con
        finally:
            con.close()

    def overview(self):
        with self._overview_lock:
            if self._overview_cache and time.monotonic() - self._overview_at < 60:
                return self._overview_cache
            with self.connection() as con:
                row = con.execute(
                    "SELECT COUNT(*) n_products, COALESCE(SUM(n_comments),0) n_comments, "
                    "COUNT(DISTINCT sub_category) n_categories FROM product_stats"
                ).fetchone()
                n_aspects = con.execute("SELECT COUNT(*) FROM comment_aspects").fetchone()[0]
                tables = {
                    name: con.execute(
                        "SELECT 1 FROM sqlite_master WHERE type=? AND name=?",
                        ("table", name),
                    ).fetchone() is not None
                    for name in ("fts_products", "fts_comments", "canonical_comment_ids")
                }
            metrics = _read_json(self.reports_dir / "metrics.json", {})
            assistant = _read_json(self.reports_dir / "metrics_assistant.json", {})
            usage = _read_json(self.reports_dir / "api_usage.json", {})
            counts_match = (
                metrics.get("data", {}).get("canonical_products") == row["n_products"]
                and metrics.get("data", {}).get("canonical_comments") == row["n_comments"]
            )
            evaluation = {
                "source": "reports/metrics_assistant.json",
                "test_cases": assistant.get("evaluation", {}).get("n_test"),
                "intent_macro_f1": assistant.get("intent", {}).get("macro_f1"),
                "search_recall_at_5": assistant.get("search", {}).get("recall_at_5"),
                "grounded_answer_positive_f1": assistant.get("grounded_answer", {}).get("positive_f1"),
                "llm_used": assistant.get("evaluation", {}).get("llm_used"),
                "note": assistant.get("evaluation", {}).get("note"),
            }
            budget = {key: usage.get(key) for key in USAGE_KEYS if key in usage}
            if budget.get("cost_usd") is None:
                budget["cost_usd"] = 0.0
            budget["hard_budget_usd"] = 2.0
            budget["stop_threshold_usd"] = 1.8
            budget["dashboard_calls"] = 0
            result = {
                "mode": "deterministic",
                "database": {
                    "name": self.db_path.name,
                    "n_products": row["n_products"],
                    "n_comments": row["n_comments"],
                    "n_aspects": n_aspects,
                    "n_categories": row["n_categories"],
                    "size_bytes": self.db_path.stat().st_size,
                    "tables": tables,
                },
                "full_data_report_matches_database": counts_match,
                "quick_check": metrics.get("data", {}).get("quick_check") if counts_match else "not_run",
                "evaluation": evaluation,
                "llm_budget": budget,
            }
            self._overview_cache = result
            self._overview_at = time.monotonic()
            return result


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "DigikalaDashboard/1.0"

    def _headers(self, content_type, length, cache="no-store"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        )
        self.end_headers()

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'none'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, path):
        entry = STATIC_FILES.get(path)
        if not entry:
            self._send_json(404, {"error": "not found"})
            return
        filename, content_type = entry
        try:
            body = (STATIC_DIR / filename).read_bytes()
        except OSError:
            self._send_json(503, {"error": "dashboard assets are unavailable"})
            return
        self._headers(content_type, len(body), cache="no-cache")
        self.wfile.write(body)

    def _send_body(self):
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise BadRequest("Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as exc:
            raise BadRequest("invalid Content-Length") from exc
        if length <= 0 or length > 65536:
            raise BadRequest("request body size must be between 1 and 65536 bytes")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise BadRequest("invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise BadRequest("JSON body must be an object")
        return payload

    def _categories(self):
        with self.server.connection() as con:
            rows = con.execute(
                "SELECT sub_category,COUNT(*) n_products,COALESCE(SUM(n_comments),0) n_comments "
                "FROM product_stats WHERE sub_category IS NOT NULL "
                "GROUP BY sub_category ORDER BY n_products DESC"
            ).fetchall()
        return [
            {
                "value": row["sub_category"],
                "label": CATEGORY_LABELS.get(row["sub_category"], row["sub_category"]),
                "n_products": row["n_products"],
                "n_comments": row["n_comments"],
            }
            for row in rows
        ]

    def _dispatch(self, path, payload):
        with self.server.connection() as con:
            if path == "/api/search":
                query = _query_text(payload)
                results, parsed = search(con, query, limit=_positive_limit(payload.get("limit", 6)))
                return {"query": query, "parsed": parsed, "results": results}
            if path == "/api/qa":
                query = _query_text(payload)
                product_id = payload.get("product_id")
                if product_id is not None:
                    product_id = _identifier(product_id, "product_id")
                else:
                    product = resolve_product(con, query)
                    if product is None:
                        return {"abstain": True, "reason": "محصول متناسب پیدا نشد.", "llm_used": False}
                    product_id = product["product_id"]
                return qa_product(con, product_id, query, use_llm=False)
            if path == "/api/compare":
                product_ids = payload.get("product_ids")
                if product_ids is None:
                    query = _query_text(payload)
                    products = resolve_products(con, query, max_products=4)
                    product_ids = [product["product_id"] for product in products]
                if (
                    not isinstance(product_ids, list)
                    or len(product_ids) > 4
                    or any(not isinstance(value, str) for value in product_ids)
                ):
                    raise BadRequest("product_ids must be a list of up to 4 strings")
                product_ids = [_identifier(value, "product_id") for value in product_ids]
                product_ids = list(dict.fromkeys(product_ids))
                if len(product_ids) < 2:
                    return {"abstain": True, "reason": "برای مقایسه دو محصول متفاوت لازم است.", "llm_used": False}
                return compare(con, product_ids, use_llm=False)
            if path == "/api/analytics":
                category = payload.get("category")
                if category is not None:
                    category = _identifier(category, "category")
                else:
                    query = _query_text(payload)
                    category = resolve_category(con, query)
                    if category is None:
                        return {"abstain": True, "reason": "دسته پیدا نشد یا مبهم است."}
                return category_report(con, category)
        raise BadRequest("unknown endpoint")

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path in STATIC_FILES:
                self._send_static(path)
            elif path == "/api/health":
                self._send_json(200, {"status": "ok", "mode": "deterministic"})
            elif path == "/api/overview":
                self._send_json(200, self.server.overview())
            elif path == "/api/categories":
                self._send_json(200, {"categories": self._categories()})
            else:
                self._send_json(404, {"error": "not found"})
        except sqlite3.Error:
            self.log_error("database request failed")
            self._send_json(503, {"error": "database is unavailable"})
        except Exception as exc:
            self.log_error("GET request failed: %s", type(exc).__name__)
            self._send_json(500, {"error": "internal server error"})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in {"/api/search", "/api/qa", "/api/compare", "/api/analytics"}:
            self._send_json(404, {"error": "not found"})
            return
        try:
            payload = self._send_body()
            result = self._dispatch(path, payload)
            self._send_json(200, result)
        except BadRequest as exc:
            self._send_json(400, {"error": str(exc)})
        except sqlite3.Error:
            self.log_error("database request failed")
            self._send_json(503, {"error": "database is unavailable"})
        except Exception as exc:
            self.log_error("POST request failed: %s", type(exc).__name__)
            self._send_json(500, {"error": "internal server error"})


def prepare_database(db_path):
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")
    con = connect(path)
    try:
        ensure_assistant_schema(con)
        ensure_analytics_cache(con)
    finally:
        con.close()
    return path


def main():
    parser = argparse.ArgumentParser(description="Run the local Digikala assistant dashboard")
    parser.add_argument("--db", default=os.environ.get("DIGIKALA_DB", "./work/smoke.sqlite"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    try:
        db_path = prepare_database(args.db)
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))
    server = DashboardServer((args.host, args.port), db_path, args.reports)
    print(f"Dashboard: http://{args.host}:{args.port}")
    print("Mode: deterministic SQL/FTS only; no LLM calls and no API keys are used.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

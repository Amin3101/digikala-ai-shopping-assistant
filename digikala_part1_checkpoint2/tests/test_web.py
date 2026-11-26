import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from assistant.web import DashboardServer, prepare_database


def build_test_database(path):
    con = sqlite3.connect(path)
    try:
        con.executescript(
            """
            CREATE TABLE assistant_meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO assistant_meta VALUES ('aspects_version','2');
            CREATE TABLE products (
                id TEXT, title_fa TEXT, Rate REAL, Rate_cnt INTEGER,
                Category1 TEXT, Category2 TEXT, Brand TEXT, Price INTEGER,
                Seller TEXT, Is_Fake INTEGER, min_price_last_month INTEGER,
                sub_category TEXT
            );
            CREATE TABLE comments (
                id TEXT, product_id TEXT, title TEXT, body TEXT,
                advantages TEXT, disadvantages TEXT, recommendation_status TEXT,
                likes INTEGER
            );
            CREATE TABLE comment_aspects (
                comment_rowid INTEGER, aspect TEXT, polarity TEXT
            );
            """
        )
        products = [
            ("p1", "کیف لوازم آرایش مدل N36", "برند اول", 1000000),
            ("p2", "کیف لوازم آرایش مدل BG01", "برند دوم", 1200000),
        ]
        con.executemany(
            "INSERT INTO products VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (pid, title, 4.5, 5, "پوشاک", "کیف", brand, price, "فروشنده", 0, price, "beauty")
                for pid, title, brand, price in products
            ],
        )
        comment_id = 0
        for product_id, _, _, _ in products:
            for index in range(5):
                comment_id += 1
                recommended = index < 4
                con.execute(
                    "INSERT INTO comments VALUES (?,?,?,?,?,?,?,?)",
                    (
                        f"c{comment_id}",
                        product_id,
                        f"عنوان {index}",
                        "کیف کاربردی و باکیفیت است؛ ایراد دوخت جزئی دارد.",
                        "ظرفیت مناسب و کیفیت خوب",
                        "بند کمربند شل است",
                        "recommended" if recommended else "not_recommended",
                        10 - index,
                    ),
                )
                con.execute(
                    "INSERT INTO comment_aspects VALUES (?,?,?)",
                    (comment_id, "کیفیت" if recommended else "دوخت", "positive" if recommended else "negative"),
                )
        con.commit()
    finally:
        con.close()


class TestDashboardAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.directory.name, "test.sqlite")
        build_test_database(cls.db_path)
        cls.db_path = prepare_database(cls.db_path)
        cls.server = DashboardServer(("127.0.0.1", 0), cls.db_path, cls.directory.name)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.directory.cleanup()

    def request(self, path, payload=None, raw=None, content_type="application/json"):
        body = raw if raw is not None else json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.base + path,
            data=body,
            headers={"Content-Type": content_type} if body is not None else {},
            method="POST" if body is not None else "GET",
        )
        try:
            response = urllib.request.urlopen(request, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read()
            headers = dict(response.headers)
        if "application/json" in headers.get("Content-Type", ""):
            data = json.loads(data.decode("utf-8"))
        return response.status, headers, data

    def test_static_rtl_page_and_security_headers(self):
        status, headers, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn('lang="fa"', body.decode("utf-8"))
        self.assertIn('dir="rtl"', body.decode("utf-8"))
        self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        status, _, body = self.request("/static/app.js")
        self.assertEqual(status, 200)
        self.assertIn("fetch(", body.decode("utf-8"))

    def test_overview_uses_canonical_counts_and_no_llm(self):
        status, _, data = self.request("/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(data["mode"], "deterministic")
        self.assertEqual(data["database"]["n_products"], 2)
        self.assertEqual(data["database"]["n_comments"], 10)
        self.assertEqual(data["database"]["n_aspects"], 10)
        self.assertEqual(data["llm_budget"]["dashboard_calls"], 0)
        self.assertTrue(data["database"]["tables"]["fts_products"])
        self.assertTrue(data["database"]["tables"]["fts_comments"])

    def test_search_returns_fts_product(self):
        status, _, data = self.request("/api/search", {"query": "کیف لوازم آرایش مدل N36"})
        self.assertEqual(status, 200)
        self.assertTrue(data["results"])
        self.assertIn("p1", [item["product_id"] for item in data["results"]])
        self.assertIsNone(data["parsed"]["fts_error"])

    def test_qa_returns_verified_evidence(self):
        status, _, data = self.request(
            "/api/qa", {"product_id": "p1", "query": "این محصول چه ایرادهایی دارد؟"}
        )
        self.assertEqual(status, 200)
        self.assertFalse(data["abstain"])
        self.assertTrue(data["evidence"])
        self.assertTrue(all(item["polarity"] == "negative" for item in data["evidence"]))
        self.assertTrue(all(data["verification"].values()))
        self.assertFalse(data["llm_used"])

    def test_irrelevant_question_abstains(self):
        status, _, data = self.request(
            "/api/qa", {"product_id": "p1", "query": "ظرف‌شویی آشپزخانه مدل ناموجودzzzz"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["abstain"])
        self.assertEqual(data["evidence"], [])

    def test_compare_requires_two_distinct_products(self):
        status, _, data = self.request("/api/compare", {"product_ids": ["p1", "p1"]})
        self.assertEqual(status, 200)
        self.assertTrue(data["abstain"])
        status, _, data = self.request("/api/compare", {"product_ids": ["p1", "p2"]})
        self.assertEqual(status, 200)
        self.assertEqual(len(data["items"]), 2)
        self.assertTrue(data["verification"]["all_stats"])
        self.assertFalse(data["llm_used"])

    def test_natural_compare_and_analytics(self):
        status, _, data = self.request(
            "/api/compare", {"query": "مقایسه کیف لوازم آرایش مدل N36 و BG01"}
        )
        self.assertEqual(status, 200)
        self.assertFalse(data.get("abstain", False))
        self.assertEqual(len(data["items"]), 2)
        status, _, categories = self.request("/api/categories")
        self.assertEqual(status, 200)
        self.assertEqual(categories["categories"][0]["value"], "beauty")
        status, _, analytics = self.request("/api/analytics", {"category": "beauty"})
        self.assertEqual(status, 200)
        self.assertEqual(analytics["n_products"], 2)
        self.assertEqual(analytics["n_comments"], 10)
        self.assertTrue(analytics["top_complaints"])
        self.assertTrue(analytics["evidence"])

    def test_invalid_inputs_are_rejected(self):
        cases = [
            ("/api/search", {"query": ""}, 400),
            ("/api/search", {"query": "کیف", "limit": 0}, 400),
            ("/api/search", {"query": "x" * 501}, 400),
            ("/api/compare", {"product_ids": "p1,p2"}, 400),
            ("/api/unknown", {}, 404),
        ]
        for path, payload, expected in cases:
            with self.subTest(path=path, payload=payload):
                status, _, data = self.request(path, payload)
                self.assertEqual(status, expected)
                self.assertIn("error", data)
        status, _, data = self.request("/api/search", raw=b"{bad", content_type="application/json")
        self.assertEqual(status, 400)
        status, _, data = self.request("/api/search", raw=b"{}", content_type="text/plain")
        self.assertEqual(status, 400)

    def test_static_path_traversal_is_not_served(self):
        for path in ("/static/../web.py", "/%2e%2e/src/assistant/web.py", "/.env"):
            with self.subTest(path=path):
                status, _, data = self.request(path)
                self.assertEqual(status, 404)
                self.assertEqual(data["error"], "not found")

    def test_api_key_is_never_exposed(self):
        secret = "dashboard-secret-must-not-appear"
        with mock.patch.dict(os.environ, {"QBC13_API_KEY": secret}):
            status, _, overview = self.request("/api/overview")
            self.assertEqual(status, 200)
            self.assertNotIn(secret, json.dumps(overview, ensure_ascii=False))
            status, _, page = self.request("/")
            self.assertEqual(status, 200)
            self.assertNotIn(secret, page.decode("utf-8"))

    def test_requests_do_not_modify_database(self):
        before = os.stat(self.db_path).st_mtime_ns
        self.request("/api/search", {"query": "کیف N36"})
        self.request("/api/qa", {"product_id": "p1", "query": "چه ایرادهایی دارد؟"})
        self.request("/api/compare", {"product_ids": ["p1", "p2"]})
        self.request("/api/analytics", {"category": "beauty"})
        self.assertEqual(os.stat(self.db_path).st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()

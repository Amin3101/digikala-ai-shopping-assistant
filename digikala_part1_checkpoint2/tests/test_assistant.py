import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from assistant.data_layer import connect, wilson
from assistant.llm import BudgetTracker, MockLLM
from assistant.qa import qa_product
from assistant.search import normalize, parse_query, resolve_products, search
from assistant.text import normalize_persian

DB = "./work/smoke.sqlite"
HAS_DB = os.path.exists(DB)


class TestWilson(unittest.TestCase):
    def test_known(self):
        lo, hi = wilson(5, 10)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_zero(self):
        self.assertEqual(wilson(0, 0), (0.0, 0.0))

    def test_one(self):
        lo, _ = wilson(10, 10)
        self.assertGreater(lo, 0.6)


class TestRouter(unittest.TestCase):
    def test_routes(self):
        from assistant.router import route
        self.assertEqual(route("مقایسه دو محصول"), "compare")
        self.assertEqual(route("پرتکرارترین شکایت"), "analytics")
        self.assertEqual(route("مردم از چه راضی بودند"), "qa")
        self.assertEqual(route("این محصول چه ایرادهایی دارد"), "qa")


class TestTextAndParsing(unittest.TestCase):
    def test_persian_normalization(self):
        self.assertEqual(normalize_persian("ك\u200cي"), "ک ی")
        self.assertEqual(normalize("قيمت، ١٢٣!"), "قیمت 123")

    def test_price_words_are_not_title_terms(self):
        parsed = parse_query("ارزان و گرون نباش")
        self.assertEqual(parsed["terms"], [])
        self.assertEqual(parsed["max_price_pct"], 0.3)

    def test_question_words_are_removed(self):
        terms = parse_query("کیف لوازم آرایش مدل N36 چه ایرادهایی دارد؟")["terms"]
        self.assertIn("N36", terms)
        self.assertNotIn("ایرادهایی", terms)
        self.assertNotIn("دارد", terms)
        self.assertEqual(parse_query("این محصول چه مزیت هایی دارد؟")["terms"], [])

    def test_product_title_does_not_restrict_evidence_terms(self):
        from assistant.qa import _evidence_terms
        product = {"title_fa": "کاور کوسن کودک طرح جنگل مدل co456"}
        question = "کاور کوسن کودک طرح جنگل مدل co456 چه ایرادهایی دارد؟"
        self.assertEqual(_evidence_terms(question, product), [])
        self.assertEqual(_evidence_terms(question + " اندازه چطور است؟", product), ["اندازه"])

    def test_positive_quality_is_not_negative_evidence(self):
        from assistant.qa import _polarity_strength
        comment = {
            "body": "یک محصول ایرانی با کیفیت بسیار بالا",
            "advantages": "nan",
            "disadvantages": "nan",
            "recommendation_status": "recommended",
        }
        self.assertEqual(_polarity_strength(comment, "negative"), 0)

    def test_uncertainty_is_not_negative_evidence(self):
        from assistant.qa import _polarity_strength
        comment = {
            "body": "پسرم خیلی دوست داشت طرحش رو البته فعلا قرنطینه است و کیفیتش رو نمیدونم چطوره",
            "advantages": "nan",
            "disadvantages": "nan",
            "recommendation_status": "recommended",
        }
        self.assertEqual(_polarity_strength(comment, "negative"), 0)

    def test_positive_size_description_is_not_negative_evidence(self):
        from assistant.qa import _polarity_strength
        comment = {
            "body": "خیلی بزرگه و ظاهرش قشنگه",
            "advantages": "nan",
            "disadvantages": "nan",
            "recommendation_status": "recommended",
        }
        self.assertLess(_polarity_strength(comment, "negative"), 2)

    def test_counterfactual_wish_is_not_positive_evidence(self):
        from assistant.qa import _polarity_strength
        comment = {
            "body": "از نظر نایلون اگه ضخیم تر بود عالی میشد",
            "advantages": "nan",
            "disadvantages": "nan",
            "recommendation_status": "recommended",
        }
        self.assertEqual(_polarity_strength(comment, "positive"), 0)
        self.assertGreaterEqual(_polarity_strength(comment, "negative"), 2)


class TestEvaluation(unittest.TestCase):
    def test_stratified_split_contains_every_intent_and_is_reproducible(self):
        from scripts.eval_assistant import stratified_split
        cases = [
            {"id": f"{intent}_{index}", "intent": intent}
            for intent, count in (("search", 20), ("qa", 20), ("compare", 10), ("analytics", 10))
            for index in range(count)
        ]
        dev, test = stratified_split(cases, seed=42)
        repeated_dev, repeated_test = stratified_split(cases, seed=42)
        self.assertEqual(dev, repeated_dev)
        self.assertEqual(test, repeated_test)
        self.assertEqual({case["intent"] for case in dev}, {"search", "qa", "compare", "analytics"})
        self.assertEqual({case["intent"] for case in test}, {"search", "qa", "compare", "analytics"})
        self.assertEqual(len(dev) + len(test), len(cases))
        self.assertFalse({case["id"] for case in dev} & {case["id"] for case in test})


class TestBudget(unittest.TestCase):
    def test_unknown_tariff_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = BudgetTracker(os.path.join(directory, "usage.json"))
            with mock.patch("assistant.llm._tariff", return_value=None):
                reservation = tracker.reserve("unknown", 100, 100)
            self.assertIsNone(reservation)
            summary = tracker.summary()
            self.assertFalse(summary["within_budget"])
            self.assertTrue(summary["stopped"])

    def test_reservation_release_and_budget_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = BudgetTracker(os.path.join(directory, "usage.json"))
            with mock.patch("assistant.llm._tariff", return_value=(1000.0, 1000.0)):
                with mock.patch.dict("assistant.llm.LIMITS", {"stop_at": 0.05}):
                    reservation = tracker.reserve("known", 10, 10)
                    self.assertIsNotNone(reservation)
                    tracker.release(reservation)
                    self.assertEqual(tracker.summary()["reserved_calls"], 0)
                    self.assertIsNotNone(tracker.reserve("known", 10, 10))
                    self.assertIsNone(tracker.reserve("known", 100, 100))

    def test_record_uses_at_least_reserved_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = BudgetTracker(os.path.join(directory, "usage.json"))
            with mock.patch("assistant.llm._tariff", return_value=(1.0, 1.0)):
                reservation = tracker.reserve("known", 100, 100)
                tracker.record(reservation, 1, 1)
            summary = tracker.summary()
            self.assertEqual(summary["paid_calls"], 1)
            self.assertEqual(summary["total_tokens"], 200)
            self.assertGreater(summary["cost_usd"], 0)

    def test_stop_threshold_blocks_next_call(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = BudgetTracker(os.path.join(directory, "usage.json"))
            with mock.patch("assistant.llm._tariff", return_value=(1.0, 1.0)):
                with mock.patch.dict("assistant.llm.LIMITS", {"stop_at": 0.00025}):
                    reservation = tracker.reserve("known", 100, 100)
                    self.assertIsNotNone(reservation)
                    tracker.record(reservation, 100, 100)
                    self.assertIsNone(tracker.reserve("known", 100, 100))
            summary = tracker.summary()
            self.assertTrue(summary["stopped"])
            self.assertLessEqual(summary["cost_usd"], 0.00025)

    def test_http_failure_releases_reservation(self):
        from assistant.llm import LLMClient
        with tempfile.TemporaryDirectory() as directory:
            usage = os.path.join(directory, "usage.json")
            cache = os.path.join(directory, "cache.json")
            with mock.patch.dict(os.environ, {"QBC13_API_KEY": "test", "QBC13_MODEL": "gpt-4o-mini"}):
                with mock.patch("assistant.llm.USAGE_PATH", usage), mock.patch("assistant.llm.CACHE_PATH", cache):
                    with mock.patch("assistant.llm.urllib.request.urlopen", side_effect=RuntimeError("offline")):
                        client = LLMClient()
                        self.assertIsNone(client.complete([{"role": "user", "content": "test"}]))
            summary = BudgetTracker(usage).summary()
            self.assertEqual(summary["reserved_calls"], 0)
            self.assertEqual(summary["paid_calls"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)

    def test_malformed_successful_response_is_recorded(self):
        from assistant.llm import LLMClient

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"not-json"

        with tempfile.TemporaryDirectory() as directory:
            usage = os.path.join(directory, "usage.json")
            cache = os.path.join(directory, "cache.json")
            with mock.patch.dict(os.environ, {"QBC13_API_KEY": "test", "QBC13_MODEL": "gpt-4o-mini"}):
                with mock.patch("assistant.llm.USAGE_PATH", usage), mock.patch("assistant.llm.CACHE_PATH", cache):
                    with mock.patch("assistant.llm.urllib.request.urlopen", return_value=Response()):
                        client = LLMClient()
                        self.assertIsNone(client.complete([{"role": "user", "content": "test"}], max_tokens=20))
            summary = BudgetTracker(usage).summary()
            self.assertEqual(summary["paid_calls"], 1)
            self.assertEqual(summary["reserved_calls"], 0)
            self.assertGreater(summary["cost_usd"], 0)

    def test_response_cache_avoids_second_http_call(self):
        from assistant.llm import LLMClient

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": "cached answer"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }).encode("utf-8")

        with tempfile.TemporaryDirectory() as directory:
            usage = os.path.join(directory, "usage.json")
            cache = os.path.join(directory, "cache.json")
            with mock.patch.dict(os.environ, {"QBC13_API_KEY": "test", "QBC13_MODEL": "gpt-4o-mini"}):
                with mock.patch("assistant.llm.USAGE_PATH", usage), mock.patch("assistant.llm.CACHE_PATH", cache):
                    with mock.patch("assistant.llm.urllib.request.urlopen", return_value=Response()) as request:
                        client = LLMClient()
                        messages = [{"role": "user", "content": "test"}]
                        self.assertEqual(client.complete(messages), "cached answer")
                        self.assertEqual(client.complete(messages), "cached answer")
                        self.assertEqual(request.call_count, 1)
            summary = BudgetTracker(usage).summary()
            self.assertEqual(summary["paid_calls"], 1)
            self.assertEqual(summary["cached_calls"], 1)


class TestCanonicalSchema(unittest.TestCase):
    def test_duplicate_comments_are_canonical_and_reuse_metadata(self):
        from assistant.data_layer import ensure_canonical_comments, ensure_fts_comments
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE TABLE comments (id TEXT, product_id TEXT, body TEXT)")
            con.executemany(
                "INSERT INTO comments VALUES (?,?,?)",
                [("c1", "p1", "first"), ("c1", "p1", "duplicate"), ("c2", "p2", "second")],
            )
            ensure_canonical_comments(con)
            rows = con.execute(
                "SELECT comment_rowid,comment_id FROM canonical_comment_ids ORDER BY comment_id"
            ).fetchall()
            self.assertEqual(rows, [(1, "c1"), (3, "c2")])
            ensure_fts_comments(con)
            statements = []
            con.set_trace_callback(statements.append)
            ensure_canonical_comments(con)
            ensure_fts_comments(con)
            self.assertFalse(any("COUNT(DISTINCT id)" in statement for statement in statements))
            self.assertFalse(any("COUNT(*)" in statement for statement in statements))
        finally:
            con.close()


@unittest.skipUnless(HAS_DB, "no smoke db")
class TestSearchQA(unittest.TestCase):
    def setUp(self):
        self.con = connect(DB)

    def tearDown(self):
        self.con.close()

    def test_search_and_fts_candidate(self):
        results, parsed = search(self.con, "کیف لوازم آرایش زنانه مدل N36")
        self.assertEqual(results[0]["product_id"], "10083379")
        self.assertEqual(results[0]["_fts"], 1)
        self.assertIn("wilson_lo", results[0])

    def test_price_only_search(self):
        results, parsed = search(self.con, "ارزان")
        self.assertEqual(parsed["terms"], [])
        self.assertGreater(len(results), 0)
        self.assertTrue(all(r["price_pct"] <= 0.3 for r in results if r["price_pct"] is not None))

    def test_unknown_search_returns_no_products(self):
        results, parsed = search(self.con, "کالای‌ناموجودzzzz")
        self.assertEqual(results, [])
        self.assertIsNone(parsed["fts_error"])

    def test_product_and_comment_counts_are_canonical(self):
        expected_products = self.con.execute("SELECT COUNT(DISTINCT id) FROM products").fetchone()[0]
        expected_comments = self.con.execute("SELECT COUNT(DISTINCT id) FROM comments").fetchone()[0]
        self.assertEqual(
            self.con.execute("SELECT COUNT(*) FROM product_stats").fetchone()[0],
            expected_products,
        )
        self.assertEqual(
            self.con.execute("SELECT COUNT(*) FROM canonical_comment_ids").fetchone()[0],
            expected_comments,
        )

    def test_qa_negative_evidence_and_verification(self):
        result = qa_product(
            self.con,
            "10083379",
            "کیف لوازم آرایش زنانه مدل N36 چه ایرادهایی دارد؟",
        )
        self.assertFalse(result["abstain"])
        self.assertTrue(result["evidence"])
        self.assertTrue(all(item["polarity"] == "negative" for item in result["evidence"]))
        self.assertTrue(all(result["verification"].values()))

    def test_qa_positive_evidence(self):
        result = qa_product(self.con, "10083379", "این محصول چه مزیت‌هایی دارد؟")
        self.assertFalse(result["abstain"])
        self.assertTrue(result["evidence"])
        self.assertTrue(all(item["polarity"] == "positive" for item in result["evidence"]))
        self.assertTrue(result["verification"]["evidence"])

    def test_unrelated_question_abstains(self):
        result = qa_product(self.con, "10083379", "ظرف‌شویی آشپزخانه مدل ناموجودzzzz")
        self.assertTrue(result["abstain"])
        self.assertEqual(result["evidence"], [])
        self.assertFalse(result["verification"]["answer"])

    def test_short_question_does_not_crash(self):
        result = qa_product(self.con, "10083379", "چی")
        self.assertIn("abstain", result)
        self.assertIn("retrieval", result)

    def test_natural_compare_resolution(self):
        products = resolve_products(
            self.con,
            "مقایسه کیف لوازم آرایش زنانه مدل N36 و BG01",
        )
        self.assertEqual(
            {product["product_id"] for product in products[:2]},
            {"10083379", "8951585"},
        )

    def test_compare_has_evidence(self):
        from assistant.compare import compare
        result = compare(self.con, ["10083379", "8951585"])
        self.assertTrue(all(item["strengths"] for item in result["items"]))
        self.assertTrue(any(item["weaknesses"] for item in result["items"]))
        self.assertTrue(result["verification"]["all_stats"])
        for item in result["items"]:
            for evidence in item["strengths"] + item["weaknesses"]:
                self.assertFalse(evidence["text"].startswith("["))
                self.assertNotEqual(evidence["text"].lower(), "nan")

    def test_analytics_counts_are_canonical(self):
        from assistant.analytics import category_report
        result = category_report(self.con, "clothe")
        expected = self.con.execute(
            "SELECT COUNT(*),COALESCE(SUM(n_comments),0) FROM product_stats WHERE sub_category='clothe'"
        ).fetchone()
        self.assertEqual(result["n_products"], expected[0])
        self.assertEqual(result["n_comments"], expected[1])
        self.assertTrue(result["evidence"])

    def test_verifier_rejects_empty_and_wrong_owner(self):
        from assistant.verifier import verify_evidence, verify_stats
        row = self.con.execute(
            "SELECT c.rowid,c.product_id FROM comments c LIMIT 1"
        ).fetchone()
        self.assertFalse(verify_evidence(self.con, "wrong", [row[0]]))
        self.assertTrue(verify_evidence(self.con, row[1], [row[0]]))
        self.assertFalse(verify_evidence(self.con, row[1], []))
        self.assertTrue(verify_stats({"n_comments": 10, "n_rec": 6, "n_notrec": 1}, []))
        self.assertFalse(verify_stats({"n_comments": 10, "n_rec": 8, "n_notrec": 3}, []))
        self.assertFalse(verify_stats({"n_comments": -1, "n_rec": 0, "n_notrec": 0}, []))
        self.assertFalse(verify_stats({}, []))

    def test_verifier_accepts_persian_and_arabic_citation_digits(self):
        from assistant.verifier import verify_answer
        self.assertTrue(verify_answer("شاهد [۶۴۰۶۷۱]", [640671]))
        self.assertTrue(verify_answer("شاهد [٦٤٠٦٧١]", [640671]))
        self.assertFalse(verify_answer("شاهد [۶۴۰۶۷۲]", [640671]))
        self.assertFalse(verify_answer("بدون شاهد", [640671]))


@unittest.skipUnless(HAS_DB, "no smoke db")
class TestCLI(unittest.TestCase):
    def run_cli(self, arguments):
        from assistant.cli import main
        output = io.StringIO()
        argv = ["assistant", "--db", DB, "--no-llm", *arguments]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
            main()
        return json.loads(output.getvalue())

    def test_natural_search(self):
        result = self.run_cli(["کیف لوازم آرایش زنانه مدل N36"])
        self.assertEqual(result["intent"], "search")
        self.assertEqual(result["results"][0]["product_id"], "10083379")

    def test_natural_qa(self):
        result = self.run_cli(["کیف لوازم آرایش زنانه مدل N36 چه ایرادهایی دارد؟"])
        self.assertEqual(result["product_id"], "10083379")
        self.assertFalse(result["abstain"])
        self.assertTrue(result["verification"]["answer"])

    def test_natural_compare(self):
        result = self.run_cli(["مقایسه کیف لوازم آرایش زنانه مدل N36 و BG01"])
        self.assertEqual(
            {item["product_id"] for item in result["items"][:2]},
            {"10083379", "8951585"},
        )
        self.assertTrue(result["verification"]["all_stats"])

    def test_natural_analytics(self):
        result = self.run_cli(["پرتکرارترین شکایت لوازم آرایش"])
        self.assertEqual(result["sub_category"], "beauty")
        self.assertGreater(result["n_comments"], 0)

    def test_no_llm_flag_never_constructs_client(self):
        from assistant.cli import main
        argv = ["assistant", "--db", DB, "--no-llm", "کیف"]
        with mock.patch.object(sys, "argv", argv):
            with mock.patch.dict(os.environ, {"QBC13_API_KEY": "must-not-be-used"}):
                with mock.patch("assistant.cli.get_llm", side_effect=AssertionError("LLM constructed")):
                    with contextlib.redirect_stdout(io.StringIO()):
                        main()


@unittest.skipUnless(HAS_DB, "no smoke db")
class TestGroundedMockLLM(unittest.TestCase):
    def test_valid_citation_uses_llm(self):
        con = connect(DB)
        try:
            baseline = qa_product(con, "10083379", "چه ایرادهایی دارد؟")
            rowid = baseline["evidence"][0]["comment_rowid"]
            llm = MockLLM({"question": json.dumps({"answer": f"نکته ثبت‌شده [{rowid}]"})})
            result = qa_product(
                con,
                "10083379",
                "چه ایرادهایی دارد؟",
                llm=llm,
                use_llm=True,
            )
            self.assertTrue(result["llm_used"])
            self.assertIsNone(result["llm_error"])
            self.assertTrue(result["verification"]["answer"])
        finally:
            con.close()

    def test_separate_citation_list_is_normalized_and_verified(self):
        con = connect(DB)
        try:
            baseline = qa_product(con, "10083379", "چه ایرادهایی دارد؟")
            rowid = baseline["evidence"][0]["comment_rowid"]
            llm = MockLLM({"question": json.dumps({
                "answer": "نکته ثبت‌شده",
                "cited_comment_rowids": [str(rowid)],
            }, ensure_ascii=False)})
            result = qa_product(
                con, "10083379", "چه ایرادهایی دارد؟", llm=llm, use_llm=True,
            )
            self.assertTrue(result["llm_used"])
            self.assertIn(f"[{rowid}]", result["answer"])
        finally:
            con.close()

    def test_invalid_separate_citation_list_falls_back(self):
        con = connect(DB)
        try:
            llm = MockLLM({"question": json.dumps({
                "answer": "پاسخ بدون شاهد در متن",
                "cited_comment_rowids": [999999999],
            })})
            result = qa_product(
                con, "10083379", "چه ایرادهایی دارد؟", llm=llm, use_llm=True,
            )
            self.assertFalse(result["llm_used"])
            self.assertEqual(result["llm_error"], "LLM citations failed verification")
            self.assertTrue(result["verification"]["answer"])
        finally:
            con.close()

    def test_invalid_citation_falls_back(self):
        con = connect(DB)
        try:
            llm = MockLLM({"question": json.dumps({"answer": "پاسخ بدون شاهد [999999999]"})})
            result = qa_product(
                con,
                "10083379",
                "چه ایرادهایی دارد؟",
                llm=llm,
                use_llm=True,
            )
            self.assertFalse(result["llm_used"])
            self.assertIsNotNone(result["llm_error"])
            self.assertTrue(result["verification"]["answer"])
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()

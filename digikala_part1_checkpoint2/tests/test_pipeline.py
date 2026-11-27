import contextlib, csv, io, json, os, pathlib, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import data_pipeline as dp

quiet = lambda *a: None


def build(tmp_path, pp, cp, **kw):
    con = dp.connect(str(tmp_path / "t.sqlite"))
    dp.ingest_csv(pp, "products", dp.PRODUCT_COLS, con, log=quiet)
    dp.ingest_csv(cp, "comments", dp.COMMENT_COLS, con, text_cols=dp.TEXT_COLS, log=quiet)
    dp.create_indexes(con, log=quiet)
    return con


# --- issue 1: hashing
class T(unittest.TestCase):
    def fx(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        tmp = pathlib.Path(d.name)
        pp, cp = dp.make_fixture(str(tmp / "fx"))
        return tmp, pp, cp

    def test_row_digest_has_no_separator_collision(self):
        assert dp.row_digest(["a\x1fb", "c"]) != dp.row_digest(["a", "b\x1fc"])
        assert dp.row_digest(["ab", ""]) != dp.row_digest(["a", "b"])
        assert dp.row_digest(["x"]) == dp.row_digest(["x"])


    def test_exact_duplicate_verified_against_columns(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        rep = dp.relational_checks(con, log=quiet)
        p = rep["products"]
        assert p["duplicate_id_groups"] == 2 and p["extra_occurrences_after_first"] == 2
        assert p["groups_exact_identical_verified"] == 1          # id 2
        assert p["groups_with_conflicting_content"] == 1           # id 3 (Price differs)
        assert p["conflicting_groups_differing_columns"]["Price"] == 1
        assert p["groups_hash_equal_but_payload_differs"] == 0
        c = rep["comments"]
        assert c["duplicate_id_groups"] == 1 and c["groups_exact_identical_verified"] == 1
        t = rep["text_duplicates_raw"]
        assert t["groups_hash_equal_but_text_differs"] == 0 and t["groups_with_conflicting_official_labels"] >= 1


    # --- issue 2: missing taxonomy and list parsing
    def test_missing_kind_and_blank_text(self):
        assert dp.missing_kind(" nan ") == "nan_variant" and dp.blank_text(" nan ") is True
        assert dp.missing_kind("NaN") == "nan_variant"
        assert dp.missing_kind("nan") == "nan" and dp.missing_kind("") == "empty" and dp.missing_kind("  ") == "whitespace"
        assert dp.missing_kind("none") == "sentinel" and dp.blank_text("none") is False
        assert dp.missing_kind("سلام") is None


    def test_parse_list_field_rejects_scalars_and_keeps_types(self):
        assert dp.parse_list_field("123") == ("not_container:int", None)
        assert dp.parse_list_field("'abc'")[0] == "not_container:str"
        st, v = dp.parse_list_field("['a', 'b']")
        assert st == "ok_list" and dp.item_kind(v) == "str"
        assert dp.parse_list_field("[1, 2]")[0] == "ok_list" and dp.item_kind([1, 2]) == "int"
        assert dp.parse_list_field("{'x': 1}")[0] == "ok_dict"
        assert dp.parse_list_field("['unclosed")[0].startswith("parse_error:")
        assert dp.parse_list_field("[" + "[" * 5 + "x" * 10)[0].startswith("parse_error:")
        assert dp.parse_list_field("x" * 30000)[0] == "too_long"


    # --- issue 3: non-finite numbers
    def test_numacc_non_finite_is_invalid_not_a_crash(self):
        a = dp.NumAcc()
        for s in ("1e999", "-1e999", "5", "nan", "", "abc", "2.5"):
            a.add(s)
        assert a.nonfinite == 2 and a.ok == 2 and a.nan == 1 and a.blank == 1 and a.bad == 1 and a.nonint == 1
        assert a.mx == 5.0 and a.summary()["non_finite"] == 2


    # --- issue 4: capped counters are not distinct counts
    def test_capped_counter_is_honest(self):
        c = dp.CappedCounter(cap=3)
        for k in "aabbccddee":
            c.add(k)
        s = c.summary()
        assert s["distinct_exact"] is None and s["distinct_tracked"] == 3 and s["overflow_rows_untracked"] == 4
        assert "__other__" not in c.c and s["total"] == 10 and s["complete"] is False
        e = dp.CappedCounter(cap=10)
        e.add("x")
        assert e.summary()["distinct_exact"] == 1 and e.summary()["full"] == {"x": 1}


    # --- issue 5: sample vs all + bad_day
    def test_profile_comments_rules_and_bad_day(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        r = dp.profile_comments(con, log=quiet, list_sample_every=1)
        ds = r["counters"]["date_status"]["full"]
        assert ds["bad_day"] == 2 and ds["ok"] == 6 and ds["nan"] == 1
        assert r["dates"]["max_key"] == 14000712 and r["dates"]["min_key"] == 14000712  # only the valid date enters the range
        assert len(r["dates"]["bad_day_examples"]) == 2
        parse = r["counters"]["adv_parse"]["full"]
        assert parse.get("dict_shaped:ok_dict") == 1 and parse.get("dict_shaped:ok_list") == 1
        assert parse.get("list_sample:not_container:int") is None  # '123' is plain_text shape, not parsed as list
        assert "ALL dict-shaped" in r["list_parse_rule"]
        assert "true_to_size_rate" not in r["numeric"] and "true_to_size_rate" in r["counters"]
        assert r["rate_out_of_0_5_range_count"] == 1                # the 2500 value


    def test_jalali_conversion_anchors(self):
        assert dp.jalali_to_gregorian(1399, 1, 1) == (2020, 3, 20)
        assert dp.jalali_to_gregorian(1400, 1, 1) == (2021, 3, 21)
        assert dp.jalali_to_gregorian(1402, 1, 1) == (2023, 3, 21)
        assert dp.jalali_to_gregorian(1399, 12, 30) == (2021, 3, 20)   # 1399 is a leap year
        assert dp.parse_jalali("۱۲ مهر ۱۴۰۰") == ("ok", (1400, 7, 12))
        assert dp.parse_jalali("31 اسفند 1400")[0] == "bad_day" and dp.parse_jalali("5 foo 1400")[0] == "bad_month"


    # --- issue 6: safe ingest / cache
    def test_failed_ingest_keeps_existing_valid_table(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        before = con.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
        bad = tmp / "bad.csv"
        with open(cp, encoding="utf-8") as f:
            txt = f.read()
        bad.write_text(txt + '15,"unterminated quote\n', encoding="utf-8")
        with self.assertRaises(csv.Error):
            dp.ingest_csv(str(bad), "comments", dp.COMMENT_COLS, con, text_cols=dp.TEXT_COLS, log=quiet)
        assert con.execute("SELECT COUNT(*) FROM comments").fetchone()[0] == before
        assert con.execute("SELECT status FROM ingest_meta WHERE tbl='comments'").fetchone()[0] == "running"
        assert dp.store_status(con, "comments", str(bad), None)[0] == "incomplete"


    def test_wrong_header_fails_before_touching_table(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        with self.assertRaises(ValueError):
            dp.ingest_csv(pp, "comments", dp.COMMENT_COLS, con, log=quiet)
        assert dp.store_status(con, "comments", cp, None)[0] == "valid"


    def test_store_status_reuse_and_stale(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        assert dp.store_status(con, "products", pp, None)[0] == "valid"
        assert dp.store_status(con, "products", pp, 3)[0] == "stale:limit_changed"
        assert dp.store_status(con, "nothing", pp, None)[0] == "missing"
        with open(pp, "a", encoding="utf-8") as f:
            f.write("9,x,1,1,a,b,c,1,s,False,0,q\n")
        assert dp.store_status(con, "products", pp, None)[0] == "stale:input_size_changed"


    def test_rehash_from_stored_raw_text(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        ref = con.execute("SELECT row_no,row_hash,txt_hash FROM comments ORDER BY row_no").fetchall()
        con.execute("UPDATE comments SET row_hash=x'00', txt_hash=x'00'")
        con.execute("UPDATE ingest_meta SET digest_version=1 WHERE tbl='comments'")
        con.commit()
        assert dp.store_status(con, "comments", cp, None)[0] == "needs_rehash"
        dp.rehash(con, "comments", dp.TEXT_COLS, log=quiet)
        assert con.execute("SELECT row_no,row_hash,txt_hash FROM comments ORDER BY row_no").fetchall() == ref
        assert dp.store_status(con, "comments", cp, None)[0] == "valid"


    def test_multiline_and_parse_error_rows(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); tmp_path = pathlib.Path(d.name)
        p = tmp_path / "c.csv"
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(dp.PRODUCT_COLS)
            w.writerow(["1", "a\nb"] + ["x"] * 10)
            f.write("2,only,three\n")
        con = dp.connect(str(tmp_path / "d.sqlite"))
        s = dp.ingest_csv(str(p), "products", dp.PRODUCT_COLS, con, log=quiet)
        assert s["rows_loaded"] == 1 and s["rows_parse_error"] == 1 and s["rows_with_newline_in_field"] == 1
        assert con.execute("SELECT n_fields FROM parse_errors").fetchone()[0] == 3


    def test_relations_orphans_and_join_inflation(self):
        tmp, pp, cp = self.fx()
        con = build(tmp, pp, cp)
        r = dp.relational_checks(con, log=quiet)
        assert r["orphans"]["orphan_comment_rows"] == 1 and r["orphans"]["orphan_distinct_product_ids"] == 1
        assert r["comments_referencing_duplicated_product_ids"] == 4   # hand count: product 2 has 3 comments, product 3 has 1
        assert r["join_inflation_if_raw_products_used"] == 4  # each dup id appears twice -> +1 row per comment


    def test_comments_only_store_does_not_crash(self):
        tmp, pp, cp = self.fx()
        con = dp.connect(str(tmp / "c.sqlite"))
        dp.ingest_csv(cp, "comments", dp.COMMENT_COLS, con, text_cols=dp.TEXT_COLS, log=quiet)
        dp.create_indexes(con, log=quiet)
        r = dp.relational_checks(con, log=quiet)
        assert r["orphans"] is None and "comments" in r and "products" not in r


    def test_cli_smoke_end_to_end_and_cache(self):
        tmp, pp, cp = self.fx()
        argv = ["run", "--mode", "smoke", "--comments-csv", cp, "--products-csv", pp, "--workdir", str(tmp / "w")]
        with contextlib.redirect_stdout(io.StringIO()):
            assert dp.main(argv) == 0
        d = tmp / "w" / "checkpoints_smoke"
        for n in ("ingest_comments.json", "ingest_products.json", "profile_comments.json", "profile_products.json", "relations.json", "run_manifest.json"):
            assert (d / n).exists(), n
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert dp.main(argv) == 0
        out = json.loads(buf.getvalue().strip().splitlines()[-1])
        assert out["ingest_comments"] == "reused" and out["profile_comments"] == "reused"
        assert dp.main(["run", "--mode", "smoke", "--workdir", str(tmp / "w")]) == 2   # no inputs -> clear error


if __name__ == "__main__":
    unittest.main()

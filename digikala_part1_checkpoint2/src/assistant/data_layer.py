"""SQLite access, canonicalization, statistics, and FTS5 indexes."""
import math
import os
import sqlite3

SCHEMA_VERSION = "2"


def connect(db_path=None):
    path = db_path or os.environ.get("DIGIKALA_DB", "./work/smoke.sqlite")
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _table_exists(con, name):
    return con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _columns(con, name):
    return [r[1] for r in con.execute(f'PRAGMA table_info("{name}")')]


def _meta(con, key):
    if not _table_exists(con, "assistant_meta"):
        return None
    row = con.execute("SELECT value FROM assistant_meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta(con, key, value):
    con.execute("CREATE TABLE IF NOT EXISTS assistant_meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute(
        "INSERT INTO assistant_meta(key,value) VALUES (?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )


def ensure_canonical_comments(con):
    con.execute("CREATE TABLE IF NOT EXISTS assistant_meta (key TEXT PRIMARY KEY, value TEXT)")
    if not _table_exists(con, "canonical_comment_ids"):
        con.execute(
            "CREATE TABLE canonical_comment_ids ("
            "comment_rowid INTEGER PRIMARY KEY, comment_id TEXT, product_id TEXT)"
        )
    current = _meta(con, "canonical_comments_version") == SCHEMA_VERSION
    has_rows = con.execute("SELECT 1 FROM canonical_comment_ids LIMIT 1").fetchone() is not None
    if not (current and has_rows):
        count = con.execute("SELECT COUNT(*) FROM canonical_comment_ids").fetchone()[0]
        source_count = con.execute("SELECT COUNT(DISTINCT id) FROM comments").fetchone()[0]
        if count != source_count:
            con.execute("DELETE FROM canonical_comment_ids")
            con.execute(
                "INSERT INTO canonical_comment_ids(comment_rowid,comment_id,product_id) "
                "SELECT MIN(rowid), id, product_id FROM comments GROUP BY id"
            )
        _set_meta(con, "canonical_comments_version", SCHEMA_VERSION)
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_canonical_comments_product "
        "ON canonical_comment_ids(product_id, comment_rowid)"
    )
    con.commit()


def ensure_indexes(con):
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_product_stats_id ON product_stats(product_id)",
        "CREATE INDEX IF NOT EXISTS idx_product_stats_category_brand "
        "ON product_stats(sub_category, Brand)",
        "CREATE INDEX IF NOT EXISTS idx_comment_aspects_comment "
        "ON comment_aspects(comment_rowid)",
        "CREATE INDEX IF NOT EXISTS idx_comment_aspects_aspect_polarity "
        "ON comment_aspects(aspect, polarity, comment_rowid)",
        "CREATE INDEX IF NOT EXISTS idx_comment_aspects_polarity_aspect "
        "ON comment_aspects(polarity, aspect, comment_rowid)",
    ]
    for statement in statements:
        con.execute(statement)
    con.commit()


def build_product_stats(con):
    ensure_canonical_comments(con)
    con.execute("DROP TABLE IF EXISTS product_stats")
    con.execute("DROP TABLE IF EXISTS _canon")
    con.execute("DROP TABLE IF EXISTS _cagg")
    con.execute("CREATE TEMP TABLE _canon AS SELECT MIN(rowid) AS rowid FROM products GROUP BY id")
    con.execute("CREATE INDEX _canon_idx ON _canon(rowid)")
    con.execute(
        "CREATE TEMP TABLE _cagg AS "
        "SELECT c.product_id, COUNT(*) AS n_comments, "
        "SUM(CASE WHEN c.recommendation_status='recommended' THEN 1 ELSE 0 END) AS n_rec, "
        "SUM(CASE WHEN c.recommendation_status='not_recommended' THEN 1 ELSE 0 END) AS n_notrec, "
        "COUNT(DISTINCT c.body) AS n_distinct_text "
        "FROM comments c JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid "
        "GROUP BY c.product_id"
    )
    con.execute("CREATE INDEX _cagg_idx ON _cagg(product_id)")
    con.execute(
        "CREATE TABLE product_stats AS "
        "SELECT p.id AS product_id, p.title_fa, p.Brand, p.Price, p.sub_category, "
        "p.Rate, p.Rate_cnt, p.Is_Fake, p.min_price_last_month, "
        "COALESCE(c.n_comments,0) AS n_comments, "
        "COALESCE(c.n_rec,0) AS n_rec, "
        "COALESCE(c.n_notrec,0) AS n_notrec, "
        "COALESCE(c.n_distinct_text,0) AS n_distinct_text "
        "FROM products p JOIN _canon cn ON cn.rowid=p.rowid "
        "LEFT JOIN _cagg c ON c.product_id=p.id"
    )
    con.execute("ALTER TABLE product_stats ADD COLUMN price_pct REAL")
    con.execute(
        "CREATE TEMP TABLE _pct AS "
        "SELECT product_id, percent_rank() OVER "
        "(PARTITION BY sub_category ORDER BY CAST(Price AS REAL)) AS price_pct "
        "FROM product_stats"
    )
    con.execute("CREATE INDEX _pct_idx ON _pct(product_id)")
    con.execute(
        "UPDATE product_stats SET price_pct="
        "(SELECT price_pct FROM _pct WHERE _pct.product_id=product_stats.product_id)"
    )
    con.execute("DROP TABLE _pct")
    con.execute("DROP TABLE _cagg")
    con.commit()
    ensure_indexes(con)


def _normalized_sql(column):
    return (
        f"REPLACE(REPLACE(REPLACE({column}, 'ي', 'ی'), 'ك', 'ک'), char(8204), ' ')"
    )


def _rebuild_products_fts(con):
    con.execute("DROP TABLE IF EXISTS fts_products")
    con.execute(
        "CREATE VIRTUAL TABLE fts_products USING fts5("
        "product_id UNINDEXED, title, tokenize='unicode61')"
    )
    con.execute(
        "INSERT INTO fts_products(product_id,title) "
        f"SELECT product_id,{_normalized_sql('title_fa')} FROM product_stats"
    )


def _rebuild_comments_fts(con):
    con.execute("DROP TABLE IF EXISTS fts_comments")
    con.execute(
        "CREATE VIRTUAL TABLE fts_comments USING fts5("
        "product_id, comment_rowid UNINDEXED, body, tokenize='unicode61')"
    )
    con.execute(
        "INSERT INTO fts_comments(rowid,product_id,comment_rowid,body) "
        f"SELECT c.rowid,c.product_id,c.rowid,{_normalized_sql('c.body')} "
        "FROM comments c JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid"
    )


def ensure_fts_products(con, rebuild=False):
    expected_cols = ["product_id", "title"]
    exists = _table_exists(con, "fts_products")
    current = _meta(con, "fts_products_version") == SCHEMA_VERSION
    if not (rebuild or not exists or not current or _columns(con, "fts_products") != expected_cols):
        return
    _rebuild_products_fts(con)
    _set_meta(con, "fts_products_version", SCHEMA_VERSION)
    con.commit()


def ensure_fts_comments(con, rebuild=False):
    expected_cols = ["product_id", "comment_rowid", "body"]
    exists = _table_exists(con, "fts_comments")
    current = _meta(con, "fts_comments_version") == SCHEMA_VERSION
    if not (rebuild or not exists or not current or _columns(con, "fts_comments") != expected_cols):
        return
    _rebuild_comments_fts(con)
    _set_meta(con, "fts_comments_version", SCHEMA_VERSION)
    con.commit()


def ensure_assistant_schema(con, rebuild=False):
    con.execute("CREATE TABLE IF NOT EXISTS assistant_meta (key TEXT PRIMARY KEY, value TEXT)")
    ensure_canonical_comments(con)
    if rebuild or not _table_exists(con, "product_stats") or _meta(con, "schema_version") != SCHEMA_VERSION:
        build_product_stats(con)
    elif not _table_exists(con, "comment_aspects") or _meta(con, "aspects_version") != SCHEMA_VERSION:
        raise RuntimeError("canonical comment_aspects is missing or stale; run scripts/build_assistant.py")
    ensure_indexes(con)
    ensure_fts_products(con, rebuild=rebuild or _meta(con, "fts_products_version") != SCHEMA_VERSION)
    ensure_fts_comments(con, rebuild=rebuild or _meta(con, "fts_comments_version") != SCHEMA_VERSION)
    _set_meta(con, "schema_version", SCHEMA_VERSION)
    _set_meta(con, "fts_products_version", SCHEMA_VERSION)
    _set_meta(con, "fts_comments_version", SCHEMA_VERSION)
    con.commit()


def build_analytics_cache(con):
    con.execute("DROP TABLE IF EXISTS category_aspects")
    con.execute(
        "CREATE TABLE category_aspects AS "
        "SELECT ps.sub_category, ca.aspect, ca.polarity, COUNT(*) n "
        "FROM comment_aspects ca "
        "JOIN canonical_comment_ids cc ON cc.comment_rowid=ca.comment_rowid "
        "JOIN product_stats ps ON ps.product_id=cc.product_id "
        "GROUP BY ps.sub_category, ca.aspect, ca.polarity"
    )
    con.execute(
        "CREATE INDEX idx_category_aspects_lookup "
        "ON category_aspects(sub_category, polarity, n DESC)"
    )
    con.execute("DROP TABLE IF EXISTS category_aspect_evidence")
    con.execute(
        "CREATE TABLE category_aspect_evidence AS "
        "SELECT sub_category, aspect, polarity, comment_rowid, id, product_id, "
        "body, recommendation_status, likes FROM ("
        "SELECT ps.sub_category, ca.aspect, ca.polarity, c.rowid AS comment_rowid, "
        "c.id, c.product_id, c.body, c.recommendation_status, "
        "CAST(c.likes AS INTEGER) AS likes, "
        "ROW_NUMBER() OVER (PARTITION BY ps.sub_category, ca.aspect, ca.polarity "
        "ORDER BY CAST(c.likes AS INTEGER) DESC, c.rowid DESC) AS rn "
        "FROM comment_aspects ca "
        "JOIN canonical_comment_ids cc ON cc.comment_rowid=ca.comment_rowid "
        "JOIN product_stats ps ON ps.product_id=cc.product_id "
        "JOIN comments c ON c.rowid=cc.comment_rowid"
        ") WHERE rn<=2"
    )
    con.execute(
        "CREATE INDEX idx_category_aspect_evidence_lookup "
        "ON category_aspect_evidence(sub_category, polarity, aspect, likes DESC)"
    )
    con.execute("CREATE TABLE IF NOT EXISTS assistant_meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute(
        "INSERT INTO assistant_meta(key,value) VALUES ('analytics_version','2') "
        "ON CONFLICT(key) DO UPDATE SET value='2'"
    )
    con.commit()


def ensure_analytics_cache(con):
    exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='category_aspects'"
    ).fetchone()
    if not exists or _meta(con, "analytics_version") != SCHEMA_VERSION:
        build_analytics_cache(con)


def product_stats(con, product_id):
    row = con.execute("SELECT * FROM product_stats WHERE product_id=?", (product_id,)).fetchone()
    if row is None:
        return None
    data = dict(row)
    n = data["n_comments"] or 0
    rec = data["n_rec"] or 0
    lo, hi = wilson(rec, n)
    data["rec_rate"] = (rec / n) if n else None
    data["wilson_lo"] = lo
    data["wilson_hi"] = hi
    return data


def get_product(con, product_id):
    row = con.execute(
        "SELECT id,title_fa,Rate,Rate_cnt,Category1,Category2,Brand,Price,Seller,"
        "Is_Fake,min_price_last_month,sub_category FROM products "
        "WHERE rowid=(SELECT MIN(rowid) FROM products WHERE id=?)",
        (product_id,),
    ).fetchone()
    return dict(row) if row else None


def get_comments(con, product_id, limit=50):
    rows = con.execute(
        "SELECT c.rowid AS rowid, c.* FROM comments c "
        "JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid "
        "WHERE cc.product_id=? "
        "ORDER BY CAST(c.likes AS INTEGER) DESC, c.rowid DESC LIMIT ?",
        (product_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def search_products_sql(con, terms, category=None, brand=None,
                        max_price_pct=None, min_rec=None, limit=20):
    query = "SELECT * FROM product_stats WHERE 1=1"
    params = []
    if category:
        query += " AND sub_category=?"
        params.append(category)
    if brand:
        query += " AND Brand=?"
        params.append(brand)
    if max_price_pct is not None:
        query += " AND (price_pct IS NULL OR price_pct <= ?)"
        params.append(max_price_pct)
    if min_rec is not None:
        query += " AND n_comments>=5 AND (CAST(n_rec AS REAL)/NULLIF(n_comments,0)) >= ?"
        params.append(min_rec)
    for term in terms:
        query += " AND title_fa LIKE ?"
        params.append(f"%{term}%")
    query += (
        " ORDER BY (CASE WHEN n_comments>0 THEN "
        "(CAST(n_rec AS REAL)/n_comments) ELSE 0 END) DESC, n_comments DESC LIMIT ?"
    )
    params.append(limit)
    return [dict(r) for r in con.execute(query, params).fetchall()]


def category_analytics(con, sub_category, top_n=10):
    rows = con.execute(
        "SELECT Brand, COUNT(*) n, AVG(CAST(Rate AS REAL)) avg_rate "
        "FROM product_stats WHERE sub_category=? GROUP BY Brand ORDER BY n DESC LIMIT ?",
        (sub_category, top_n),
    ).fetchall()
    return [dict(r) for r in rows]


def brand_breakdown(con, sub_category):
    rows = con.execute(
        "SELECT Brand, COUNT(*) n_products, COALESCE(SUM(n_comments),0) n_comments "
        "FROM product_stats WHERE sub_category=? GROUP BY Brand ORDER BY n_products DESC",
        (sub_category,),
    ).fetchall()
    return [dict(r) for r in rows]

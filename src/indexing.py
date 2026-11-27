import sqlite3
from pathlib import Path

import pandas as pd

from src import config
from src.ranking import calculate_bayesian_scores
from src.text_processing import clean_text, normalize_text

REQUIRED_COLUMNS = ["id", "title_fa_clean", "Category1", "Category2", "Brand", "Price", "Rate", "Rate_cnt"]


def prepare_products(products, m="auto"):
    missing = [c for c in REQUIRED_COLUMNS if c not in products.columns]
    if missing:
        raise ValueError(f"Missing product columns: {missing}")

    df = products[REQUIRED_COLUMNS].copy()
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates(subset="id", keep="first")

    df["title_display"] = df["title_fa_clean"].map(clean_text)
    df = df[df["title_display"] != ""].copy()
    df["title"] = df["title_display"].map(normalize_text)
                                                                                        
                                                                                 
    df["title_head"] = df["title"].map(lambda t: " ".join(t.split()[:2]))
    for col in ["Category1", "Category2", "Brand"]:
        df[col] = df[col].map(normalize_text)
    for col in ["Price", "Rate", "Rate_cnt"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df, global_mean, m_used = calculate_bayesian_scores(df, "Rate", "Rate_cnt", m=m)
    return df, global_mean, m_used


def build_search_index(products, db_path=config.SEARCH_DB, m="auto"):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    df, global_mean, m_used = prepare_products(products, m=m)

    conn = sqlite3.connect(str(db_path))
    try:
        try:
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts_test USING fts5(content)")
            conn.execute("DROP TABLE fts_test")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("SQLite FTS5 is unavailable in this Python build.") from exc

        for table in ["product_fts", "products", "meta_values", "meta"]:
            conn.execute(f"DROP TABLE IF EXISTS {table}")

        conn.execute("""
            CREATE TABLE products (
                id TEXT PRIMARY KEY, title TEXT, title_head TEXT, title_display TEXT,
                category1 TEXT, category2 TEXT, brand TEXT,
                price REAL, rating REAL, rating_count REAL, bayesian_score REAL
            )""")
        conn.execute("""
            CREATE VIRTUAL TABLE product_fts USING fts5(
                product_id UNINDEXED, title, title_head, brand, category1, category2, tokenize='unicode61'
            )""")
        conn.execute("CREATE TABLE meta_values (kind TEXT, value TEXT, n INTEGER)")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value REAL)")

        out = df.rename(columns={
            "Category1": "category1", "Category2": "category2", "Brand": "brand",
            "Price": "price", "Rate": "rating", "Rate_cnt": "rating_count",
        })[["id", "title", "title_head", "title_display", "category1", "category2", "brand",
            "price", "rating", "rating_count", "bayesian_score"]]
        out.to_sql("products", conn, if_exists="append", index=False, chunksize=50_000)

        conn.execute("""
            INSERT INTO product_fts (product_id, title, title_head, brand, category1, category2)
            SELECT id, title, title_head, brand, category1, category2 FROM products""")
        conn.execute("INSERT INTO product_fts(product_fts) VALUES('optimize')")

        for col in ["brand", "category1", "category2", "price"]:
            conn.execute(f"CREATE INDEX idx_products_{col} ON products({col})")

                                                                                        
        cat_counts = pd.concat([out["category1"], out["category2"]]).value_counts()
        values = [("category", v, int(n)) for v, n in cat_counts.items() if v]
        values += [("brand", v, int(n)) for v, n in out["brand"].value_counts().items() if v]
        conn.executemany("INSERT INTO meta_values VALUES (?, ?, ?)", values)
        conn.executemany("INSERT INTO meta VALUES (?, ?)",
                         [("global_mean", global_mean), ("bayesian_m", m_used), ("n_products", len(out))])
        conn.commit()
    finally:
        conn.close()

    print(f"Indexed {len(df):,} products (global mean={global_mean:.1f}, m={m_used:g}) -> {db_path}")
    return db_path


def build_assistant_index(products, comments, db_path=config.ASSISTANT_DB, m="auto"):

    import os
    import sqlite3

    from src.analytics import import_reviews

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    building_path = db_path.with_name(db_path.stem + ".building" + db_path.suffix)
    building_path.unlink(missing_ok=True)
    try:
        build_search_index(products, building_path, m=m)
        conn = sqlite3.connect(str(building_path))
        try:
            import_reviews(conn, comments)
            product_count = conn.execute("SELECT count(*) FROM products").fetchone()[0]
            review_count = conn.execute("SELECT count(*) FROM review").fetchone()[0]
            fts_product_count = conn.execute("SELECT count(*) FROM product_fts").fetchone()[0]
            fts_review_count = conn.execute("SELECT count(*) FROM review_fts").fetchone()[0]
            if product_count != fts_product_count or review_count != fts_review_count:
                raise RuntimeError("Database validation failed: FTS row counts do not match base tables")
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"SQLite integrity check failed: {integrity}")
        finally:
            conn.close()
        os.replace(building_path, db_path)
    finally:
        building_path.unlink(missing_ok=True)

    print(f"Built assistant database: {product_count:,} products, {review_count:,} reviews -> {db_path}")
    return db_path

"""Build canonical Section 2 tables and FTS indexes for a SQLite store."""
import argparse
import json
import os
import sys

sys.path.insert(0, "src")
from assistant.aspects import assign_aspects, build_aspect_dictionary
from assistant.data_layer import (
    SCHEMA_VERSION,
    build_analytics_cache,
    build_product_stats,
    connect,
    ensure_assistant_schema,
    ensure_canonical_comments,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.environ.get("DIGIKALA_DB", "./work/assistant_full/digikala.sqlite"))
    parser.add_argument("--aspect-dict", default=None)
    args = parser.parse_args()
    con = connect(args.db)
    try:
        ensure_canonical_comments(con)
        build_product_stats(con)
        aspect_path = args.aspect_dict or os.path.join(os.path.dirname(args.db), "aspect_dict.json")
        build_aspect_dictionary(con, aspect_path)
        assign_aspects(con, aspect_path)
        build_analytics_cache(con)
        con.execute("CREATE TABLE IF NOT EXISTS assistant_meta (key TEXT PRIMARY KEY, value TEXT)")
        con.execute(
            "INSERT INTO assistant_meta(key,value) VALUES ('schema_version',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )
        con.commit()
        ensure_assistant_schema(con)
        summary = {
            "db": args.db,
            "products": con.execute("SELECT COUNT(*) FROM products").fetchone()[0],
            "canonical_products": con.execute("SELECT COUNT(*) FROM product_stats").fetchone()[0],
            "comments": con.execute("SELECT COUNT(*) FROM comments").fetchone()[0],
            "canonical_comments": con.execute("SELECT COUNT(*) FROM canonical_comment_ids").fetchone()[0],
            "comment_aspects": con.execute("SELECT COUNT(*) FROM comment_aspects").fetchone()[0],
            "fts_products": con.execute("SELECT COUNT(*) FROM fts_products").fetchone()[0],
            "fts_comments": con.execute("SELECT COUNT(*) FROM fts_comments").fetchone()[0],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        con.close()


if __name__ == "__main__":
    main()

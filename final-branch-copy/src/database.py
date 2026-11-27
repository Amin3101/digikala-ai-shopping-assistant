import sqlite3
from pathlib import Path

from src import config
from src.review_retrieval import retrieve_reviews


class Database:
    def __init__(self, db_path=config.ASSISTANT_DB):
        self.path = Path(db_path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found. Run: python -m src.build_index")
        self.con = sqlite3.connect(str(self.path))
        self.con.row_factory = sqlite3.Row

    def get_product(self, product_id):
        row = self.con.execute("SELECT * FROM products WHERE id=?", (str(product_id),)).fetchone()
        return dict(row) if row else None

    def get_product_reviews(self, product_id, query=None, limit=20):
        if query:
            return retrieve_reviews(self.con, product_id, query, limit=limit)
        rows = self.con.execute(
            "SELECT id AS review_id,pid AS product_id,quote,status FROM review WHERE pid=? ORDER BY id LIMIT ?",
            (str(product_id), int(limit)),
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self):
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

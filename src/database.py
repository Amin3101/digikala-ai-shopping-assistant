import duckdb

from src import config


class Database:
    def __init__(self):
        for path in (config.PRODUCTS_CLEAN, config.COMMENTS_CLEAN):
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Run: python -m src.preprocess")
        self.con = duckdb.connect(":memory:") 

    def get_product(self, product_id):
        return self.con.execute(
            "SELECT * FROM read_parquet(?) WHERE id = ? LIMIT 1",
            [str(config.PRODUCTS_CLEAN), int(product_id)],
        ).df()

    def get_product_reviews(self, product_id, limit=100, only_substantive=True):
        
        query = "SELECT * FROM read_parquet(?) WHERE product_id = ?"
        if only_substantive:
            query += " AND is_substantive"
        query += " ORDER BY likes DESC, id LIMIT ?"
        return self.con.execute(
            query, [str(config.COMMENTS_CLEAN), int(product_id), int(limit)]
        ).df()

    def close(self):
        self.con.close()

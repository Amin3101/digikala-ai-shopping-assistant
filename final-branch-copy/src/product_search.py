import sqlite3
from pathlib import Path

import pandas as pd

from src import config
from src.query_parser import parse_query
from src.ranking import add_hybrid_score
from src.text_processing import STOPWORDS, expand_synonyms

OUTPUT_COLUMNS = [
    "id", "title_fa_clean", "Category1", "Category2", "Brand", "Price", "Rate", "Rate_cnt",
    "bayesian_score", "bm25_score", "relevance_score", "quality_score", "hybrid_score",
]
_SELECT = """
    p.id AS id, p.title_display AS title_fa_clean, p.category1 AS Category1,
    p.category2 AS Category2, p.brand AS Brand, p.price AS Price, p.rating AS Rate,
    p.rating_count AS Rate_cnt, p.bayesian_score AS bayesian_score
"""
                                                                               
RELAX_ORDER = ["min_rating", "brand", "category"]


class ProductSearchEngine:
    def __init__(self, db_path=config.SEARCH_DB, price_factor=None, min_brand_products=None):
        db_path = Path(db_path)
        if not db_path.exists():
            raise FileNotFoundError(f"{db_path} not found. Run: python -m src.build_index")
        self.conn = sqlite3.connect(str(db_path))
        self.price_factor = (config.QUERY_TO_DATA_PRICE_FACTOR
                             if price_factor is None else price_factor)
        self.categories = [r[0] for r in self.conn.execute(
            "SELECT value FROM meta_values WHERE kind='category'")]
        self.brands = [r[0] for r in self.conn.execute(
            "SELECT value FROM meta_values WHERE kind='brand' AND n >= ?",
            (config.MIN_BRAND_PRODUCTS if min_brand_products is None else min_brand_products,))]
        self.last_filters = None

    def close(self):
        self.conn.close()

    @staticmethod
    def make_fts_query(text):
        """Safe FTS5 query: quoted prefix terms joined with OR (BM25 ranks multi-term hits first)."""
        tokens = [t for t in expand_synonyms(text)
                  if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
        tokens = list(dict.fromkeys(tokens))
        if not tokens:
            return None
        return " OR ".join('"' + t.replace('"', '""') + '"*' for t in tokens)

    @staticmethod
    def _conditions(filters, min_rating_count, exclude_unpriced):
        conds, params = [], []
        if filters.get("category"):
            conds.append("(p.category1 = ? OR p.category2 = ?)")
            params += [filters["category"]] * 2
        if filters.get("brand"):
            conds.append("p.brand = ?")
            params.append(filters["brand"])
        if filters.get("min_price") is not None:
            conds.append("p.price >= ?")
            params.append(filters["min_price"])
        if filters.get("max_price") is not None:
            conds.append("p.price <= ?")
            params.append(filters["max_price"])
        if filters.get("min_rating") is not None:
            conds.append("p.rating >= ?")
            params.append(filters["min_rating"])
        if min_rating_count:
            conds.append("p.rating_count >= ?")
            params.append(min_rating_count)
        if exclude_unpriced:
            conds.append("p.price > 0")
        return conds, params

    _STRUCTURED_ORDER = {
        "cheapest": "p.price ASC",
        "most_expensive": "p.price DESC",
        "most_reviewed": "p.rating_count DESC",
    }

    def _retrieve(self, filters, candidate_limit, min_rating_count, exclude_unpriced,
                  sort_by="best_match"):
        conds, params = self._conditions(filters, min_rating_count, exclude_unpriced)
        fts_query = self.make_fts_query(filters["search_text"])

        if fts_query:
            where = " AND ".join(["product_fts MATCH ?"] + conds)
            sql = f"""
                SELECT {_SELECT}, bm25(product_fts, 1.0, 5.0, 8.0, 2.0, 1.0, 1.0) AS bm25_score
                FROM product_fts JOIN products p ON p.id = product_fts.product_id
                WHERE {where} ORDER BY bm25_score ASC LIMIT ?"""
            args = [fts_query, *params, candidate_limit]
        else:                           
            where = ("WHERE " + " AND ".join(conds)) if conds else ""
            sql = f"""
                SELECT {_SELECT}, 0.0 AS bm25_score FROM products p
                {where} ORDER BY {self._STRUCTURED_ORDER.get(sort_by, "p.bayesian_score DESC")}
                LIMIT ?"""
            args = [*params, candidate_limit]

        cur = self.conn.execute(sql, args)
        return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])

    @staticmethod
    def _relax(filters, key):
        relaxed = dict(filters)
        if key in ("brand", "category") and relaxed.get(key):
                                                                                        
            relaxed["search_text"] = f"{relaxed['search_text']} {relaxed[key]}".strip()
        relaxed[key] = None
        return relaxed

    def search(self, query, limit=10, candidate_limit=1000, relevance_weight=0.7,
               quality_weight=0.3, min_rating_count=None, sort_by=None,
               exclude_unpriced=True, relax=True):
        """Returns a DataFrame; `.attrs["filters"]` holds the parsed query and
        `.attrs["relaxed"]` lists constraints dropped to get any result."""
        filters = parse_query(query, categories=self.categories, brands=self.brands,
                              price_factor=self.price_factor)
        self.last_filters = filters
        selected_sort = sort_by or filters["sort_by"]

        used, dropped = filters, []
        results = self._retrieve(used, candidate_limit, min_rating_count, exclude_unpriced, selected_sort)
        if results.empty and relax:
            for key in RELAX_ORDER:
                if not used.get(key):
                    continue
                used = self._relax(used, key)
                dropped.append(key)
                results = self._retrieve(used, candidate_limit, min_rating_count, exclude_unpriced, selected_sort)
                if not results.empty:
                    break

        results.attrs["filters"] = filters
        results.attrs["relaxed"] = dropped
        if results.empty:
            return results

                                                                                      
        if selected_sort == "best_rated":
            relevance_weight, quality_weight = 0.3, 0.7
        results = add_hybrid_score(results, relevance_weight, quality_weight)

        sort_rules = {
            "cheapest": ("Price", True),
            "most_expensive": ("Price", False),
            "most_reviewed": ("Rate_cnt", False),
        }
        if selected_sort in sort_rules:
            col, asc = sort_rules[selected_sort]
            results = results.sort_values([col, "hybrid_score"], ascending=[asc, False], na_position="last")
        else:
            results = results.sort_values("hybrid_score", ascending=False)

        results["Price_toman"] = results["Price"] / self.price_factor
        out = results[OUTPUT_COLUMNS + ["Price_toman"]].head(limit).reset_index(drop=True)
        out.attrs["filters"], out.attrs["relaxed"] = filters, dropped
        return out

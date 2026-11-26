import json
import os
import random
import sqlite3
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from assistant.search import parse_query

DB = os.environ.get("DIGIKALA_DB", os.path.join(ROOT, "work", "assistant_full", "digikala.sqlite"))
OUT = os.path.join(ROOT, "evaluation", "section2_cases.jsonl")
random.seed(42)


def sample_products(con, where, params, count):
    ids = [row[0] for row in con.execute(
        f"SELECT product_id FROM product_stats WHERE {where} ORDER BY product_id", params
    )]
    chosen = random.sample(ids, min(count, len(ids)))
    products = []
    for product_id in chosen:
        row = con.execute(
            "SELECT product_id,title_fa,sub_category FROM product_stats WHERE product_id=?",
            (product_id,),
        ).fetchone()
        products.append(dict(row))
    return products


def search_query(title):
    terms = parse_query(title)["terms"]
    if "کتاب" in terms and "کتابی" in terms:
        terms.remove("کتابی")
    return " ".join(terms[:10]) or title


con = sqlite3.connect(DB)
con.row_factory = sqlite3.Row
try:
    cases = []
    for product in sample_products(con, "n_comments>=10", (), 20):
        cases.append({
            "id": f"search_{product['product_id']}",
            "intent": "search",
            "query": search_query(product["title_fa"]),
            "gold_product_id": product["product_id"],
            "gold_category": product["sub_category"],
        })
    for product in sample_products(con, "n_comments>=20", (), 20):
        cases.append({
            "id": f"qa_{product['product_id']}",
            "intent": "qa",
            "query": f"{product['title_fa']} چه ایرادهایی دارد؟",
            "gold_product_id": product["product_id"],
            "gold_evidence_type": "negative",
        })
    categories = [row[0] for row in con.execute(
        "SELECT DISTINCT sub_category FROM product_stats WHERE sub_category IS NOT NULL ORDER BY sub_category"
    )]
    for index in range(10):
        category = categories[index % len(categories)]
        products = sample_products(con, "sub_category=? AND n_comments>=10", (category,), 2)
        if len(products) < 2:
            continue
        cases.append({
            "id": f"compare_{index}",
            "intent": "compare",
            "query": f"مقایسه {products[0]['title_fa']} و {products[1]['title_fa']}",
            "gold_product_ids": [products[0]["product_id"], products[1]["product_id"]],
            "gold_category": category,
        })
    for index in range(10):
        category = categories[index % len(categories)]
        cases.append({
            "id": f"analytics_{index}",
            "intent": "analytics",
            "query": f"پرتکرارترین شکایت {category}",
            "gold_category": category,
        })
finally:
    con.close()

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as handle:
    for case in cases:
        handle.write(json.dumps(case, ensure_ascii=False) + "\n")
print("cases", len(cases))

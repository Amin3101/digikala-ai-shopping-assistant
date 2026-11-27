"""CLI for search, grounded QA, comparison, and manager analytics."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from .analytics import category_report, resolve_category
from .compare import compare
from .data_layer import connect, ensure_assistant_schema
from .llm import get_llm
from .qa import qa_product
from .router import route
from .search import resolve_product, resolve_products, search


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.environ.get("DIGIKALA_DB", "./work/smoke.sqlite"))
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("query", nargs="*")
    parser.add_argument("--product", default=None)
    parser.add_argument("--compare", nargs="*", default=None)
    parser.add_argument("--category", default=None)
    args = parser.parse_args()
    con = connect(args.db)
    try:
        ensure_assistant_schema(con)
        query = " ".join(args.query).strip()
        use_llm = bool(os.environ.get("QBC13_API_KEY")) and not args.no_llm
        llm = get_llm() if use_llm else None
        if args.compare:
            _print(compare(con, args.compare, llm=llm, use_llm=use_llm))
            return
        if args.category:
            _print(category_report(con, args.category))
            return
        if args.product:
            _print(qa_product(con, args.product, query, llm=llm, use_llm=use_llm))
            return
        if not query:
            parser.print_help()
            return
        intent = route(query)
        if intent == "search":
            results, parsed = search(con, query)
            _print({"intent": intent, "parsed": parsed, "results": results})
        elif intent == "qa":
            product = resolve_product(con, query)
            if product is None:
                _print({"intent": intent, "abstain": True, "reason": "no product found"})
            else:
                _print(qa_product(con, product["product_id"], query, llm=llm, use_llm=use_llm))
        elif intent == "compare":
            products = resolve_products(con, query)
            if len(products) < 2:
                _print({"intent": intent, "abstain": True, "reason": "need 2 distinct products"})
            else:
                _print(compare(
                    con,
                    [product["product_id"] for product in products],
                    llm=llm,
                    use_llm=use_llm,
                ))
        elif intent == "analytics":
            category = resolve_category(con, query)
            if category is None:
                _print({"intent": intent, "abstain": True, "reason": "category not found or ambiguous"})
            else:
                _print(category_report(con, category))
    finally:
        con.close()


if __name__ == "__main__":
    main()

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from src import config
from src.analytics import answer, compare, manager
from src.indexing import build_assistant_index
from src.text_processing import clean_text
from src.product_search import ProductSearchEngine


def build(path, products_source, comments_source):

    products = pd.read_csv(products_source, low_memory=False)
    if "title_fa_clean" not in products.columns:
        products = products.copy()
        products = products.drop_duplicates().drop_duplicates(subset="id", keep="first")
        products["title_fa_clean"] = products["title_fa"].map(clean_text)
    return build_assistant_index(products, comments_source, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, default=config.ASSISTANT_DB)
    sub = parser.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build', help='Build a unified database from source CSV files')
    b.add_argument('--products', default=config.PRODUCTS_RAW)
    b.add_argument('--comments', default=config.COMMENTS_RAW)

    sub.add_parser('search').add_argument('query')
    q = sub.add_parser('ask')
    q.add_argument('id'); q.add_argument('question')
    q.add_argument('--llm', action='store_true')
    q.add_argument('--generate', action='store_true')
    c = sub.add_parser('compare')
    c.add_argument('ids', nargs='+')
    c.add_argument('--generate', action='store_true', help='Generate a Persian comparison with the configured LLM')
    m = sub.add_parser('manager')
    m.add_argument('category'); m.add_argument('--min-reviews', type=int, default=20)
    m.add_argument('--generate', action='store_true', help='Generate a Persian management report with the configured LLM')

    a = parser.parse_args()
    if a.cmd == 'build':
        return build(a.db, a.products, a.comments)
    if not a.db.is_file():
        parser.error('ابتدا دستور build را اجرا کنید: python -m src.build_index')

    if a.cmd == 'search':
        engine = ProductSearchEngine(a.db)
        try:
            df = engine.search(a.query, relax=False)
            out = {'فیلترها': df.attrs['filters'], 'نتایج': json.loads(df.to_json(orient='records'))}
        finally:
            engine.close()
    else:
        conn = sqlite3.connect(str(a.db))
        try:
            if a.cmd == 'ask':
                question = a.question
                if a.llm:
                    from src.model import plan
                    try:
                        question = plan(question)
                    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
                        print('مدل در دسترس نیست یا خروجی نامعتبر است؛ استفاده از سؤال اصلی:', type(exc).__name__, file=sys.stderr)
                out = answer(conn, a.id, question)
                out['پرسش پردازش‌شده'] = question
                if a.generate:
                    from src.model import generate_answer
                    try:
                        out = generate_answer(a.question, out)
                    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
                        out['generation'] = 'baseline fallback: ' + str(exc)
            elif a.cmd == 'compare':
                out = compare(conn, a.ids)
                if a.generate:
                    from src.model import generate_comparison
                    try:
                        out = generate_comparison(out)
                    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
                        out['generation'] = 'failed: ' + str(exc)
                        print('LLM generation failed; returning structured comparison:', type(exc).__name__, file=sys.stderr)
            else:
                out = manager(conn, a.category, a.min_reviews)
                if a.generate:
                    from src.model import generate_manager_report
                    try:
                        out = generate_manager_report(out)
                    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
                        out['generation'] = 'failed: ' + str(exc)
                        print('LLM generation failed; returning structured manager analytics:', type(exc).__name__, file=sys.stderr)
        except ValueError as exc:
            parser.error(str(exc))
        finally:
            conn.close()
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == '__main__':
    main()

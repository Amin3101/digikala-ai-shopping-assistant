import sqlite3

import pytest

from src.assistant import build
from src.analytics import compare


def _demo_db(tmp_path):
    from pathlib import Path

    demo = Path(__file__).resolve().parents[1] / 'demo'
    db_path = tmp_path / 'assistant.db'
    build(db_path, demo / 'products.csv', demo / 'comments.csv')
    return db_path


def test_compare_returns_catalog_metrics_and_review_evidence(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = compare(db, ['252058', '3331597'])

    assert len(result['محصولات']) == 2
    assert {row['معیار'] for row in result['مقایسه معیارها']} >= {
        'کمترین قیمت', 'بالاترین امتیاز کاتالوگ', 'بیشترین تعداد رأی امتیاز کاتالوگ'
    }
    assert len(result['شواهد مزایا و معایب']) == 2
    assert result['شواهد مزایا و معایب'][0]['product_id'] == '252058'
    assert 'بهترین انتخاب کلی نیست' in result['استنتاج']


def test_compare_deduplicates_ids_and_requires_two_products(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        with pytest.raises(ValueError, match='حداقل دو محصول'):
            compare(db, ['252058', '252058'])

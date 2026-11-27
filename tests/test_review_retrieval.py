import sqlite3

from src.assistant import build
from src.analytics import answer
from src.review_retrieval import make_review_fts_query, retrieve_reviews


def _demo_db(tmp_path):
    demo = __import__('pathlib').Path(__file__).resolve().parents[1] / 'demo'
    db_path = tmp_path / 'assistant.db'
    build(db_path, demo / 'products.csv', demo / 'comments.csv')
    return db_path


def test_review_fts_query_is_safe_and_normalized():
    query = make_review_fts_query('کیفیت Galaxy S24')
    assert 'کیفیت' in query
    assert 'galaxy' in query
    assert 's24' in query


def test_retrieval_returns_relevant_review_and_metadata(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        results = retrieve_reviews(db, '252058', 'بسته بندی', limit=5)
    assert results
    assert results[0]['review_id'] == '9897229'
                                                                                                
    assert results[0]['status'] == 'recommended'


def test_question_answer_does_not_use_recommendation_as_aspect_sentiment(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = answer(db, '252058', 'بسته بندی چطور بوده؟')
    assert any(r['review_id'] == '9897229' for r in result['شواهد'])

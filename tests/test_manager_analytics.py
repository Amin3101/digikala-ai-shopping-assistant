import sqlite3
from pathlib import Path

from src.assistant import build
from src.analytics import manager


def _manager_db(tmp_path):
    demo = Path(__file__).resolve().parents[1] / 'demo'
    db_path = tmp_path / 'manager.db'
    build(db_path, demo / 'products.csv', demo / 'comments.csv')
    with sqlite3.connect(db_path) as db:
                                                                                 
                                                                            
        db.executemany(
            '''INSERT INTO products
               (id,title,title_head,title_display,category1,category2,brand,price,rating,rating_count,bayesian_score)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
            [
                ('9001', 'کتاب تست', 'کتاب تست', 'کتاب تست', 'کتاب', 'کتاب صوتی', 'برند الف', 100000, 80, 20, 75),
                ('9002', 'محصول بدون نظر', 'محصول بدون', 'محصول بدون نظر', 'کتاب صوتی', '', 'برند ب', 200000, 70, 5, 70),
                ('9003', 'محصول با رأی مساوی', 'محصول با', 'محصول با رأی مساوی', 'کتاب صوتی', '', 'برند ج', 150000, 75, 8, 72),
            ],
        )
        db.executemany(
            'INSERT INTO review(id,pid,status,quote,searchable) VALUES (?,?,?,?,?)',
            [(f'r{i}', '9001', status, 'متن نظر', 'متن نظر')
             for i, status in enumerate(
                 ['recommended', 'recommended', 'not_recommended', 'not_recommended',
                  'not_recommended', 'not_recommended'], start=1)]
            + [(f'e{i}', '9003', status, 'متن نظر', 'متن نظر')
               for i, status in enumerate(
                   ['recommended', 'recommended', 'not_recommended', 'not_recommended'], start=1)]
        )
        db.executemany(
            'INSERT INTO aspect(pid,rid,sign,topic,phrase) VALUES (?,?,?,?,?)',
            [
                ('9001', 'r1', 'disadvantages', 'کیفیت', 'کیفیت پایین'),
                ('9001', 'r2', 'disadvantages', 'کیفیت', 'کیفیت نامناسب'),
                ('9001', 'r3', 'disadvantages', 'بسته بندی', 'بسته بندی ضعیف'),
            ],
        )
    return db_path


def test_manager_aggregates_category_reviews_and_votes_without_double_counting(tmp_path):
    db_path = _manager_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = manager(db, 'کتاب صوتی', min_reviews=4)

                                                                                       
    assert result['پوشش']['products'] == 4
    assert result['پوشش']['reviews'] == 12
    assert result['پوشش']['yes'] == 5
    assert result['پوشش']['votes'] == 12
    assert result['پوشش']['negative_votes'] == 7
    assert result['پوشش']['positive_vote_rate_pct'] == round(100 * 5 / 12, 2)
    brands = {row['brand']: row for row in result['برندها']}
    assert brands['برند الف']['reviews'] == 6
    assert brands['برند الف']['yes'] == 2
    assert brands['برند الف']['votes'] == 6
    assert brands['برند الف']['products'] == 1
    assert brands['برند الف']['negative_votes'] == 4
    assert brands['برند الف']['positive_vote_rate_pct'] == round(100 * 2 / 6, 2)
    assert brands['برند ب']['reviews'] == 0
    assert brands['برند ب']['positive_vote_rate_pct'] is None


def test_manager_reports_explicit_complaints_and_respects_minimum_review_threshold(tmp_path):
    db_path = _manager_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = manager(db, 'کتاب صوتی', min_reviews=4)

    complaints = {row['topic']: row['mentions'] for row in result['شکایت‌ها در فیلد معایب']}
    assert complaints['کیفیت'] == 2
                                                                      
    assert complaints['بسته بندی'] == 2
    dissatisfied = result['محصولات پرنظر با کمتر از نصف آرای موافق']
                                                                                   
    assert [row['id'] for row in dissatisfied] == ['9001']
    assert dissatisfied[0]['yes'] == 2
    assert dissatisfied[0]['votes'] == 6
    assert dissatisfied[0]['negative_votes'] == 4
    assert dissatisfied[0]['positive_vote_rate_pct'] == round(100 * 2 / 6, 2)
    assert result['توضیح معیارها']['reviews'] == 'تعداد رکوردهای نظر؛ نه تعداد افراد یکتا'


def test_manager_empty_category_returns_zero_coverage_and_empty_lists(tmp_path):
    db_path = _manager_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = manager(db, 'دسته ناموجود')

    assert result['پوشش']['products'] == 0
    assert result['پوشش']['reviews'] == 0
    assert result['پوشش']['yes'] == 0
    assert result['پوشش']['votes'] == 0
    assert result['پوشش']['positive_vote_rate_pct'] is None
    assert result['شکایت‌ها در فیلد معایب'] == []
    assert result['برندها'] == []
    assert result['محصولات پرنظر با کمتر از نصف آرای موافق'] == []

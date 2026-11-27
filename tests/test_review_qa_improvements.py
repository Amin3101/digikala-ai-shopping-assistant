import io
import json
import sqlite3
from pathlib import Path

from src.assistant import build
from src.analytics import answer
from src.hybrid_retrieval import detect_query_topics, detect_topic_polarity


class EmptyVectorIndex:
    def search(self, query, top_k=10, product_id=None, db=None):
        return []


class OneReviewVectorIndex:
    def search(self, query, top_k=10, product_id=None, db=None):
        return [{"review_id": "9897229", "similarity": 0.91}]


def _demo_db(tmp_path):
    demo = Path(__file__).resolve().parents[1] / "demo"
    db_path = tmp_path / "assistant.db"
    build(db_path, demo / "products.csv", demo / "comments.csv")
    return db_path


def _insert_review(db, review_id, quote, sign, phrase):
    db.execute(
        "INSERT INTO review(id,pid,status,quote,searchable) VALUES (?,?,?,?,?)",
        (review_id, "252058", "recommended", quote, quote),
    )
    db.execute(
        "INSERT INTO review_fts(review_id,product_id,searchable) VALUES (?,?,?)",
        (review_id, "252058", quote),
    )
    db.execute(
        "INSERT INTO aspect(pid,rid,sign,topic,phrase) VALUES (?,?,?,?,?)",
        ("252058", review_id, sign, "کیفیت", phrase),
    )


def test_quality_is_detected_as_a_review_topic():
    assert "quality" in detect_query_topics("کیفیت این محصول چطور است؟")
    assert detect_topic_polarity("این محصول بسیار با کیفیت است", "quality") == "positive"
    assert detect_topic_polarity("کیفیت این کالا نامناسب است", "quality") == "negative"


def test_quality_question_retrieves_both_positive_and_negative_evidence(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        _insert_review(
            db, "90001", "کیفیت عالی و جنس خوب", "advantages", "کیفیت عالی"
        )
        _insert_review(
            db, "90002", "کیفیت نامناسب و جنس ضعیف", "disadvantages", "کیفیت نامناسب"
        )
        db.commit()

    with sqlite3.connect(db_path) as db:
        result = answer(
            db,
            "252058",
            "کیفیت این محصول چطور است؟",
            vector_index=EmptyVectorIndex(),
        )

    ids = {item["review_id"] for item in result["شواهد"]}
    assert {"90001", "90002"}.issubset(ids)
                                                                                     
    assert all(
        "کیفیت" in item["quote"] or item.get("aspect_topics")
        for item in result["شواهد"]
    )


def test_value_question_returns_vote_metrics_and_review_excerpts(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = answer(
            db,
            "252058",
            "آیا این محصول ارزش خرید دارد؟",
            vector_index=OneReviewVectorIndex(),
        )

    metrics = result["آمار رأی پیشنهاد خرید"]
    assert metrics["positive_votes"] == 1
    assert metrics["negative_votes"] == 1
    assert metrics["total_explicit_votes"] == 2
    assert metrics["positive_vote_rate_pct"] == 50.0
    assert any(item["review_id"] == "9897229" for item in result["شواهد"])


def test_generate_answer_keeps_vote_metrics_without_exposing_review_ids(monkeypatch):
    from src import model

    payload = {
        "choices": [{
            "message": {
                "content": json.dumps({
                    "claims": [{
                        "review_ids": ["9897229"],
                        "sentence": "یکی از کاربران از بسته‌بندی محصول رضایت نداشته است."
                    }]
                }, ensure_ascii=False)
            }
        }],
        "usage": {"total_tokens": 100},
    }
    monkeypatch.setenv("SHOP_MODEL", "qwen2.5:3b")
    monkeypatch.setattr(
        model.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ),
    )

    result = model.generate_answer(
        "آیا این محصول ارزش خرید دارد؟",
        {
            "پاسخ": "۱ از ۲ رأی صریح، پیشنهاد خرید بوده است (۵۰٪).",
            "آمار رأی پیشنهاد خرید": {
                "positive_votes": 1,
                "negative_votes": 1,
                "total_explicit_votes": 2,
                "positive_vote_rate_pct": 50.0,
            },
            "شواهد": [{
                "review_id": "9897229",
                "quote": "بسته بندی جالبی نداشت",
            }],
        },
    )

    assert result["generation"] == "model"
    assert result["پاسخ"].startswith("۱ از ۲ رأی صریح")
    assert "9897229" not in result["پاسخ"]


def test_generate_answer_preserves_metrics_without_review_quotes(monkeypatch):
    from src.model import generate_answer

    result = {
        "پاسخ": "برای این محصول ۲ رأی صریح ثبت شده است.",
        "آمار رأی پیشنهاد خرید": {
            "positive_votes": 1,
            "negative_votes": 1,
            "total_explicit_votes": 2,
            "positive_vote_rate_pct": 50.0,
        },
        "شواهد": [{"id": "9897229", "status": "recommended"}],
    }

    generated = generate_answer("آیا ارزش خرید دارد؟", result)

    assert generated["پاسخ"] == result["پاسخ"]
    assert generated["generation"] == "metrics_only: no review excerpts"

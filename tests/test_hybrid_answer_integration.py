import sqlite3

from src.assistant import build
from src.analytics import answer


class FakeVectorIndex:
    def search(self, query, top_k=10, product_id=None, db=None):
                                                                           
        return [{"review_id": "9897229", "similarity": 0.91}]


def _demo_db(tmp_path):
    demo = __import__("pathlib").Path(__file__).resolve().parents[1] / "demo"
    db_path = tmp_path / "assistant.db"
    build(db_path, demo / "products.csv", demo / "comments.csv")
    return db_path


def test_answer_uses_hybrid_retrieval_when_vector_index_is_supplied(tmp_path):
    db_path = _demo_db(tmp_path)
    with sqlite3.connect(db_path) as db:
        result = answer(
            db,
            "252058",
            "ظاهر جعبه هنگام تحویل",
            vector_index=FakeVectorIndex(),
        )

    assert result["روش بازیابی"] == "hybrid_rag"
    assert result["شواهد"]
    assert result["شواهد"][0]["review_id"] == "9897229"
    assert result["شواهد"][0]["semantic_rank"] == 1
    assert result["جزئیات بازیابی"]["semantic"] >= 1

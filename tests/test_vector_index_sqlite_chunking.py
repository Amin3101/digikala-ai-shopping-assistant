import sqlite3
import sys
import types

import numpy as np

                                                                             
                                                          
sys.modules.setdefault('faiss', types.ModuleType('faiss'))
sentence_transformers = types.ModuleType('sentence_transformers')
class _UnusedSentenceTransformer:
    def __init__(self, *args, **kwargs):
        raise RuntimeError('Transformer model should not be initialized in this test')

sentence_transformers.SentenceTransformer = _UnusedSentenceTransformer
sys.modules.setdefault('sentence_transformers', sentence_transformers)

from src.vector_index import ReviewVectorIndex


class FakeEmbedder:
    def encode_query(self, query):
        return np.array([[1.0, 0.0]], dtype=np.float32)


class FakeFaissIndex:
    d = 2
    ntotal = 1200

    def search(self, query_vector, k):
        positions = np.arange(k, dtype=np.int64).reshape(1, -1)
        scores = np.linspace(1.0, 0.1, k, dtype=np.float32).reshape(1, -1)
        return scores, positions


def test_global_index_product_filter_chunks_sqlite_parameters():
    connection = sqlite3.connect(':memory:')
    connection.execute('CREATE TABLE review (id INTEGER PRIMARY KEY, pid TEXT)')
    connection.executemany(
        'INSERT INTO review(id, pid) VALUES (?, ?)',
        [(i + 1, 'product-1') for i in range(1200)],
    )

    vector_index = ReviewVectorIndex.__new__(ReviewVectorIndex)
    vector_index.embedder = FakeEmbedder()
    vector_index.index = FakeFaissIndex()
    vector_index.review_ids = np.arange(1, 1201, dtype=np.int64)
    vector_index.metadata = {'product_id': None}

    results = vector_index.search(
        'test query',
        top_k=1100,
        product_id='product-1',
        db=connection,
    )

    assert len(results) == 1100
    assert results[0]['review_id'] == 1
    assert results[-1]['review_id'] == 1100
    connection.close()


class FakeBuiltFaissIndex:
    def __init__(self, dimension):
        self.d = dimension
        self.ntotal = 0

    def add(self, vectors):
        self.ntotal = len(vectors)


def test_global_build_samples_across_full_review_id_range(tmp_path, monkeypatch):
    import src.vector_index as vector_module

    class BuildEmbedder:
        def encode_passages(self, texts, batch_size=64):
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(vector_module, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(vector_module, "INDEX_PATH", tmp_path / "reviews.faiss")
    monkeypatch.setattr(vector_module, "IDS_PATH", tmp_path / "review_ids.npy")
    monkeypatch.setattr(vector_module, "META_PATH", tmp_path / "metadata.json")
    monkeypatch.setattr(vector_module.faiss, "IndexFlatIP", FakeBuiltFaissIndex, raising=False)
    monkeypatch.setattr(vector_module.faiss, "write_index", lambda index, path: None, raising=False)

    db_path = tmp_path / "reviews.db"
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE review (id INTEGER PRIMARY KEY, pid TEXT, quote TEXT)")
    connection.executemany(
        "INSERT INTO review(id, pid, quote) VALUES (?, ?, ?)",
        [(i, "target-product" if 800 <= i <= 900 else "other", f"review {i}") for i in range(1, 1001)],
    )
    connection.commit()
    connection.close()

    built = ReviewVectorIndex(embedder=BuildEmbedder()).build(
        db_path=db_path,
        limit=100,
        batch_size=20,
        sampling="systematic",
    )

    indexed_ids = np.load(tmp_path / "review_ids.npy")
    assert len(indexed_ids) == 100
    assert indexed_ids.min() > 1
    assert indexed_ids.max() > 900
                                                                          
                                                               
    assert any(800 <= int(review_id) <= 900 for review_id in indexed_ids)
    assert built.metadata["sampling"]["strategy"] == "systematic"

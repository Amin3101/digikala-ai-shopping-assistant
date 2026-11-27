import sqlite3
import sys
import types

import numpy as np

                                                                                      
faiss_stub = types.ModuleType("faiss")
faiss_stub.METRIC_INNER_PRODUCT = 0
sentence_transformers = types.ModuleType("sentence_transformers")


class _UnusedSentenceTransformer:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("A real transformer should not be initialized in this test")


sentence_transformers.SentenceTransformer = _UnusedSentenceTransformer
sys.modules.setdefault("faiss", faiss_stub)
sys.modules.setdefault("sentence_transformers", sentence_transformers)

from src import full_vector_index as module


class FakeEmbedder:
    def encode_passages(self, texts, batch_size=64):
        vectors = np.zeros((len(texts), 4), dtype=np.float32)
        for i, text in enumerate(texts):
            vectors[i, hash(text) % 4] = 1.0
        return vectors


class FakeFlat:
    def __init__(self, dimension):
        self.d = dimension


class FakeIVFPQ:
    def __init__(self, quantizer, dimension, nlist, pq_m, nbits, metric):
        self.d = dimension
        self.nlist = nlist
        self.nprobe = 1
        self.ntotal = 0

    def train(self, vectors):
        assert len(vectors) >= 256

    def add(self, vectors):
        self.ntotal += len(vectors)


def test_full_index_builder_streams_all_reviews_and_writes_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(module.faiss, "IndexFlatIP", FakeFlat, raising=False)
    monkeypatch.setattr(module.faiss, "IndexIVFPQ", FakeIVFPQ, raising=False)
    monkeypatch.setattr(module.faiss, "write_index", lambda index, path: open(path, "wb").close(), raising=False)

    db_path = tmp_path / "reviews.db"
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE review (id TEXT PRIMARY KEY, quote TEXT)")
    connection.executemany(
        "INSERT INTO review(id, quote) VALUES (?, ?)",
        [(str(i), f"review text {i}") for i in range(1, 301)],
    )
    connection.commit()
    connection.close()

    builder = module.FullReviewVectorIndexBuilder(embedder=FakeEmbedder())
    metadata = builder.build(
        db_path=db_path,
        output_dir=tmp_path / "full_index",
        batch_size=32,
        train_sample_size=256,
        nlist=4,
        pq_m=2,
        nbits=2,
        checkpoint_every=100,
    )

    ids = np.load(tmp_path / "full_index" / "review_ids.npy")
    assert len(ids) == 300
    assert len(np.unique(ids)) == 300
    assert metadata["count"] == 300
    assert metadata["complete"] is True
    assert metadata["index_type"] == "IndexIVFPQ"
    assert (tmp_path / "full_index" / "reviews.faiss").exists()
    assert not (tmp_path / "full_index" / "checkpoint.json").exists()

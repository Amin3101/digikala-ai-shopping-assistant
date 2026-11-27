
import json
import os
import sqlite3
from pathlib import Path

import faiss
import numpy as np

from src.embeddings import ReviewEmbedder
from src import config


INDEX_DIR = Path(os.environ.get("SHOP_VECTOR_INDEX_DIR", config.PROCESSED_DIR / "embeddings"))
INDEX_PATH = INDEX_DIR / "reviews.faiss"
IDS_PATH = INDEX_DIR / "review_ids.npy"
META_PATH = INDEX_DIR / "metadata.json"


class ReviewVectorIndex:
    def __init__(self, embedder=None):
        self.embedder = embedder or ReviewEmbedder()

        self.index = None
        self.review_ids = None
        self.metadata = None

    def build(
        self,
        db_path,
        limit=100_000,
        batch_size=128,
        product_id=None,
        sampling="systematic",
    ):
        

        if limit < 1:
            raise ValueError("limit must be positive")

        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        if sampling not in {"systematic", "first"}:
            raise ValueError("sampling must be 'systematic' or 'first'")

        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        print("Connecting to database...")

        db = sqlite3.connect(db_path)

        try:
            sampling_info = {"strategy": "product_specific" if product_id is not None else sampling}

            if product_id is None:
                if sampling == "systematic":
                                                                               
                                                                               
                                                                             
                                                                                
                                                                               
                    stats = db.execute(
                        "SELECT COUNT(*), MIN(id), MAX(id) FROM review "
                        "WHERE quote IS NOT NULL AND quote <> ''"
                    ).fetchone()
                    eligible_count, min_id, max_id = stats
                    if not eligible_count:
                        rows = []
                    elif eligible_count <= limit:
                        rows = db.execute(
                            "SELECT id, quote FROM review "
                            "WHERE quote IS NOT NULL AND quote <> '' ORDER BY id"
                        ).fetchall()
                        sampling_info.update({"eligible_reviews": int(eligible_count), "stride": 1, "offset": 0})
                    else:
                        stride = max(1, int((int(max_id) - int(min_id) + 1 + limit - 1) // limit))
                        offset = stride // 2
                        rows = db.execute(
                            "SELECT id, quote FROM review "
                            "WHERE quote IS NOT NULL AND quote <> '' AND ((id - ?) % ?) = ? "
                            "ORDER BY id LIMIT ?",
                            (int(min_id), stride, offset, int(limit)),
                        ).fetchall()

                                                                               
                                                                               
                                                                              
                        if len(rows) < limit:
                            remaining = int(limit) - len(rows)
                            fill_rows = db.execute(
                                "SELECT id, quote FROM review "
                                "WHERE quote IS NOT NULL AND quote <> '' "
                                "AND ((id - ?) % ?) <> ? ORDER BY id LIMIT ?",
                                (int(min_id), stride, offset, remaining),
                            ).fetchall()
                            rows.extend(fill_rows)

                        sampling_info.update({
                            "eligible_reviews": int(eligible_count),
                            "stride": int(stride),
                            "offset": int(offset),
                        })
                else:
                    rows = db.execute(
                        "SELECT id, quote FROM review "
                        "WHERE quote IS NOT NULL AND quote <> '' ORDER BY id LIMIT ?",
                        (int(limit),),
                    ).fetchall()
                    sampling_info.update({"eligible_reviews": None, "stride": None, "offset": None})

            else:
                query = """
                    SELECT id, quote
                    FROM review
                    WHERE quote IS NOT NULL
                      AND quote <> ''
                      AND pid = ?
                    ORDER BY id
                    LIMIT ?
                """

                rows = db.execute(
                    query,
                    (str(product_id), int(limit))
                ).fetchall()

        finally:
            db.close()

        if not rows:
            raise ValueError(
                f"No reviews found for product_id={product_id}"
            )

        print(f"Found {len(rows):,} reviews.")
        print("Generating embeddings...")

        ids = []
        vector_batches = []

        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]

            batch_ids = [
                int(row[0])
                for row in batch
            ]

            texts = [
                str(row[1])
                for row in batch
            ]

            batch_vectors = self.embedder.encode_passages(
                texts,
                batch_size=min(64, batch_size)
            )

            ids.extend(batch_ids)
            vector_batches.append(batch_vectors)

            processed = min(
                start + len(batch),
                len(rows)
            )

            print(
                f"Embedded {processed:,} / {len(rows):,}"
            )

        vectors = np.concatenate(
            vector_batches,
            axis=0
        ).astype(np.float32)

        ids = np.asarray(
            ids,
            dtype=np.int64
        )

        if vectors.shape[0] != len(ids):
            raise ValueError(
                "Number of vectors does not match number of IDs."
            )

        dimension = vectors.shape[1]

        print("Building FAISS index...")

                                         
                                                               
        index = faiss.IndexFlatIP(dimension)

        index.add(vectors)

        print("Saving index...")

        faiss.write_index(
            index,
            str(INDEX_PATH)
        )

        np.save(
            IDS_PATH,
            ids
        )

        metadata = {
            "model": getattr(self.embedder, "model_name", "unknown"),
            "dimension": int(dimension),
            "count": int(len(ids)),
            "metric": "inner_product_normalized",
            "limit": int(limit),
            "sampling": sampling_info,
            "product_id": (
                str(product_id)
                if product_id is not None
                else None
            ),
        }

        META_PATH.write_text(
            json.dumps(
                metadata,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        self.index = index
        self.review_ids = ids
        self.metadata = metadata

        print("\nIndex successfully created!")
        print(f"Indexed reviews: {index.ntotal:,}")
        print(f"Embedding dimension: {dimension}")
        print(f"Product ID: {product_id}")
        print(f"Index path: {INDEX_PATH}")

        return self

    def load(self):
        """
        Load an existing FAISS index and its review IDs.
        """

        required_files = [
            INDEX_PATH,
            IDS_PATH,
            META_PATH,
        ]

        for path in required_files:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required index file not found: {path}"
                )

        print("Loading FAISS index...")

        self.index = faiss.read_index(
            str(INDEX_PATH)
        )

        self.review_ids = np.load(
            IDS_PATH,
            allow_pickle=False
        )

        self.metadata = json.loads(
            META_PATH.read_text(encoding="utf-8")
        )

        if self.index.ntotal != len(self.review_ids):
            raise ValueError(
                "FAISS index size does not match review ID count."
            )

        if self.index.d != self.metadata["dimension"]:
            raise ValueError(
                "FAISS dimension does not match metadata."
            )

        indexed_model = self.metadata.get("model")
        active_model = getattr(self.embedder, "model_name", None)
        if indexed_model and active_model and indexed_model != active_model:
            raise ValueError(
                f"Embedding model mismatch: index uses {indexed_model}, "
                f"but active model is {active_model}. Rebuild the index first."
            )

                                                                              
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = int(self.metadata.get("nprobe", 32))

        print(
            f"Loaded {self.index.ntotal:,} reviews."
        )

        return self

    def search(
        self,
        query,
        top_k=10,
        product_id=None,
        candidate_multiplier=10,
        db=None,
    ):
        

        if self.index is None:
            raise RuntimeError(
                "Index is not loaded. Call load() or build() first."
            )

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if product_id is not None:
            indexed_product = self.metadata.get("product_id")

            if (
                indexed_product is not None
                and str(indexed_product) != str(product_id)
            ):
                raise ValueError(
                    "This index belongs to a different product. "
                    f"Indexed product: {indexed_product}, "
                    f"requested product: {product_id}"
                )

        query_vector = self.embedder.encode_query(query)

        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match FAISS index."
            )

        indexed_product = self.metadata.get("product_id")
        needs_product_filter = (
            product_id is not None
            and indexed_product is None
            and db is not None
        )

                                                                              
                                                                               
                                            
        search_k = min(
            self.index.ntotal,
            top_k if indexed_product is not None
            else top_k * max(1, candidate_multiplier),
        )

        results = []
        while search_k > 0:
            scores, positions = self.index.search(query_vector, search_k)
            candidates = []
            for score, position in zip(scores[0], positions[0]):
                if position < 0:
                    continue
                candidates.append((
                    int(self.review_ids[position]),
                    float(score),
                ))

            allowed_ids = None
            if needs_product_filter and candidates:
                candidate_ids = [str(review_id) for review_id, _ in candidates]
                allowed_ids = set()

                                                                            
                                                                         
                                                                            
                                           
                chunk_size = 900
                for start in range(0, len(candidate_ids), chunk_size):
                    candidate_chunk = candidate_ids[start:start + chunk_size]
                    placeholders = ",".join("?" for _ in candidate_chunk)
                    rows = db.execute(
                        f"SELECT id FROM review WHERE pid=? AND id IN ({placeholders})",
                        (str(product_id), *candidate_chunk),
                    ).fetchall()
                    allowed_ids.update(str(row[0]) for row in rows)

            results = [
                {"review_id": review_id, "similarity": score}
                for review_id, score in candidates
                if allowed_ids is None or str(review_id) in allowed_ids
            ][:top_k]

            if len(results) >= top_k or search_k >= self.index.ntotal:
                break
            search_k = min(self.index.ntotal, search_k * 2)

        return results

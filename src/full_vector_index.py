

from __future__ import annotations

import json
import random
import sqlite3
from array import array
from pathlib import Path

import faiss
import numpy as np

from src.embeddings import ReviewEmbedder


DEFAULT_OUTPUT_DIR = Path("processed/embeddings_full")


class FullReviewVectorIndexBuilder:
    def __init__(self, embedder=None):
        self.embedder = embedder or ReviewEmbedder()

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict) -> None:
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp_path.replace(path)

    @staticmethod
    def _reservoir_training_texts(db_path: Path, sample_size: int, seed: int = 42):
        """Deterministic reservoir sample without sorting the whole table randomly."""
        rng = random.Random(seed)
        reservoir = []
        seen = 0
        connection = sqlite3.connect(db_path)
        try:
            cursor = connection.execute(
                "SELECT quote FROM review "
                "WHERE quote IS NOT NULL AND TRIM(quote) <> ''"
            )
            while True:
                rows = cursor.fetchmany(10_000)
                if not rows:
                    break
                for (quote,) in rows:
                    seen += 1
                    value = str(quote)
                    if len(reservoir) < sample_size:
                        reservoir.append(value)
                    else:
                        position = rng.randrange(seen)
                        if position < sample_size:
                            reservoir[position] = value
                if seen % 500_000 < 10_000:
                    print(f"Training-sample scan: {seen:,} reviews")
        finally:
            connection.close()
        return reservoir, seen

    def build(
        self,
        db_path,
        output_dir=DEFAULT_OUTPUT_DIR,
        batch_size=64,
        train_sample_size=100_000,
        nlist=2048,
        pq_m=48,
        nbits=8,
        checkpoint_every=250_000,
        resume=True,
    ):
        db_path = Path(db_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        final_index_path = output_dir / "reviews.faiss"
        final_ids_path = output_dir / "review_ids.npy"
        final_meta_path = output_dir / "metadata.json"
        working_ids_path = output_dir / "review_ids.working.npy"
        checkpoint_meta_path = output_dir / "checkpoint.json"

        if batch_size < 1 or train_sample_size < 1 or checkpoint_every < 1:
            raise ValueError("batch_size, train_sample_size, and checkpoint_every must be positive")

        connection = sqlite3.connect(db_path)
        try:
            eligible_count = int(connection.execute(
                "SELECT COUNT(*) FROM review "
                "WHERE quote IS NOT NULL AND TRIM(quote) <> ''"
            ).fetchone()[0])
            if eligible_count == 0:
                raise ValueError("No reviews with non-empty text were found")

            checkpoint = None
            if not resume and checkpoint_meta_path.exists():
                old_checkpoint = json.loads(checkpoint_meta_path.read_text(encoding="utf-8"))
                for key in ("index_file", "ids_file"):
                    if old_checkpoint.get(key):
                        (output_dir / old_checkpoint[key]).unlink(missing_ok=True)
                checkpoint_meta_path.unlink(missing_ok=True)
            if resume and checkpoint_meta_path.exists():
                checkpoint = json.loads(checkpoint_meta_path.read_text(encoding="utf-8"))
                if checkpoint.get("eligible_reviews") != eligible_count:
                    raise ValueError(
                        "Database review count differs from the saved checkpoint. "
                        "Use a fresh output directory or remove the incomplete checkpoint."
                    )
                checkpoint_index_path = output_dir / checkpoint["index_file"]
                checkpoint_ids_path = output_dir / checkpoint["ids_file"]
                if not checkpoint_index_path.exists() or not checkpoint_ids_path.exists():
                    raise FileNotFoundError("Checkpoint metadata exists but its index or ID file is missing")
                index = faiss.read_index(str(checkpoint_index_path))
                saved_ids = np.load(checkpoint_ids_path, allow_pickle=False)
                processed = int(checkpoint["indexed_count"])
                last_id = checkpoint.get("last_id")
                if index.ntotal != processed or len(saved_ids) != processed:
                    raise ValueError("Checkpoint index and review ID file are inconsistent")
                ids = np.lib.format.open_memmap(
                    working_ids_path, mode="w+", dtype=np.int64,
                    shape=(eligible_count,),
                )
                ids[:processed] = saved_ids
                ids.flush()
                print(f"Resuming from checkpoint: {processed:,}/{eligible_count:,}")
            else:
                print(f"Eligible reviews: {eligible_count:,}")
                print("Sampling review texts to train the compressed FAISS index...")
                training_texts, scanned_count = self._reservoir_training_texts(
                    db_path, min(train_sample_size, eligible_count)
                )
                if scanned_count != eligible_count:
                    raise RuntimeError("Review count changed while preparing the training sample")
                training_vectors = self.embedder.encode_passages(
                    training_texts, batch_size=min(64, batch_size)
                ).astype(np.float32, copy=False)
                dimension = int(training_vectors.shape[1])
                actual_nlist = min(int(nlist), max(1, len(training_vectors) // 40))
                if dimension % pq_m != 0:
                    raise ValueError(f"Embedding dimension {dimension} must be divisible by pq_m={pq_m}")
                if len(training_vectors) < max(actual_nlist, 256):
                    raise ValueError("Not enough training vectors for the requested IVF-PQ configuration")

                quantizer = faiss.IndexFlatIP(dimension)
                index = faiss.IndexIVFPQ(
                    quantizer, dimension, actual_nlist, pq_m, nbits,
                    faiss.METRIC_INNER_PRODUCT,
                )
                print(
                    f"Training IVF-PQ: dimension={dimension}, nlist={actual_nlist}, "
                    f"PQ={pq_m}x{nbits} bits"
                )
                index.train(training_vectors)
                index.nprobe = min(32, actual_nlist)
                del training_vectors, training_texts

                working_ids_path.unlink(missing_ok=True)
                ids = np.lib.format.open_memmap(
                    working_ids_path,
                    mode="w+",
                    dtype=np.int64,
                    shape=(eligible_count,),
                )
                processed = 0
                last_id = None

                                                                                  
            if last_id is None:
                cursor = connection.execute(
                    "SELECT id, quote FROM review "
                    "WHERE quote IS NOT NULL AND TRIM(quote) <> '' ORDER BY id"
                )
            else:
                cursor = connection.execute(
                    "SELECT id, quote FROM review "
                    "WHERE quote IS NOT NULL AND TRIM(quote) <> '' AND id > ? ORDER BY id",
                    (last_id,),
                )

            next_checkpoint = ((processed // checkpoint_every) + 1) * checkpoint_every
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                texts = [str(row[1]) for row in rows]
                batch_ids = np.asarray([int(row[0]) for row in rows], dtype=np.int64)
                vectors = self.embedder.encode_passages(
                    texts, batch_size=min(64, batch_size)
                ).astype(np.float32, copy=False)
                if vectors.shape != (len(rows), index.d):
                    raise ValueError("Embedding output shape does not match the FAISS index")
                index.add(vectors)
                ids[processed:processed + len(rows)] = batch_ids
                processed += len(rows)
                last_id = rows[-1][0]

                if processed >= next_checkpoint:
                    ids.flush()
                    previous_checkpoint = checkpoint
                    checkpoint_index_path = output_dir / f"reviews.checkpoint.{processed}.faiss"
                    checkpoint_ids_path = output_dir / f"review_ids.checkpoint.{processed}.npy"
                    temp_index_path = checkpoint_index_path.with_suffix(".faiss.tmp")
                    faiss.write_index(index, str(temp_index_path))
                    temp_index_path.replace(checkpoint_index_path)
                    temp_ids_path = checkpoint_ids_path.with_suffix(".npy.tmp")
                    with temp_ids_path.open("wb") as handle:
                        np.save(handle, np.asarray(ids[:processed], dtype=np.int64))
                    temp_ids_path.replace(checkpoint_ids_path)
                    checkpoint_payload = {
                        "model": getattr(self.embedder, "model_name", "unknown"),
                        "dimension": int(index.d),
                        "eligible_reviews": eligible_count,
                        "indexed_count": processed,
                        "last_id": last_id,
                        "index_file": checkpoint_index_path.name,
                        "ids_file": checkpoint_ids_path.name,
                        "index_type": "IndexIVFPQ",
                        "nlist": int(index.nlist),
                        "nprobe": int(index.nprobe),
                        "pq_m": int(pq_m),
                        "nbits": int(nbits),
                    }
                    self._write_json_atomic(checkpoint_meta_path, checkpoint_payload)
                    checkpoint = checkpoint_payload
                    if previous_checkpoint:
                        (output_dir / previous_checkpoint["index_file"]).unlink(missing_ok=True)
                        (output_dir / previous_checkpoint["ids_file"]).unlink(missing_ok=True)
                    print(f"Checkpoint saved: {processed:,}/{eligible_count:,}")
                    next_checkpoint += checkpoint_every

            ids.flush()
            if processed != eligible_count:
                raise RuntimeError(
                    f"Index build stopped at {processed:,} of {eligible_count:,} reviews. "
                    "The last checkpoint can be resumed."
                )
            if index.ntotal != processed:
                raise RuntimeError("FAISS vector count does not match the indexed review count")

            faiss.write_index(index, str(final_index_path))
            np.save(final_ids_path, np.asarray(ids, dtype=np.int64))
            metadata = {
                "model": getattr(self.embedder, "model_name", "unknown"),
                "dimension": int(index.d),
                "count": int(processed),
                "metric": "inner_product_normalized",
                "index_type": "IndexIVFPQ",
                "nlist": int(index.nlist),
                "nprobe": int(index.nprobe),
                "pq_m": int(pq_m),
                "nbits": int(nbits),
                "eligible_reviews": eligible_count,
                "sampling": {"strategy": "full_database", "eligible_reviews": eligible_count},
                "product_id": None,
                "complete": True,
            }
            self._write_json_atomic(final_meta_path, metadata)
            working_ids_path.unlink(missing_ok=True)
            if checkpoint:
                (output_dir / checkpoint["index_file"]).unlink(missing_ok=True)
                (output_dir / checkpoint["ids_file"]).unlink(missing_ok=True)
            checkpoint_meta_path.unlink(missing_ok=True)
            print("\nFull review index successfully created.")
            print(f"Indexed reviews: {processed:,}")
            print(f"Index: {final_index_path}")
            print(f"IDs: {final_ids_path}")
            return metadata
        finally:
            connection.close()

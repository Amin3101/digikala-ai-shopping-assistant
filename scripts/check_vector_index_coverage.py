
import argparse
import sqlite3
from pathlib import Path

import numpy as np

from src import config
from src.vector_index import IDS_PATH, META_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-id", required=True, help="Product ID to inspect")
    parser.add_argument("--db", type=Path, default=config.ASSISTANT_DB, help="SQLite assistant database")
    args = parser.parse_args()

    if not IDS_PATH.exists():
        raise FileNotFoundError(f"Review ID file not found: {IDS_PATH}")

    indexed_ids = np.load(IDS_PATH, allow_pickle=False)
    metadata = {}
    if META_PATH.exists():
        import json
        metadata = json.loads(META_PATH.read_text(encoding="utf-8"))

    connection = sqlite3.connect(args.db)
    try:
        total = connection.execute(
            "SELECT COUNT(*) FROM review WHERE pid=? AND quote IS NOT NULL AND quote <> ''",
            (str(args.product_id),),
        ).fetchone()[0]

        indexed_for_product = 0
        chunk_size = 900
        for start in range(0, len(indexed_ids), chunk_size):
            chunk = [int(value) for value in indexed_ids[start:start + chunk_size]]
            if not chunk:
                continue
            placeholders = ",".join("?" for _ in chunk)
            indexed_for_product += connection.execute(
                f"SELECT COUNT(*) FROM review WHERE pid=? AND id IN ({placeholders})",
                (str(args.product_id), *chunk),
            ).fetchone()[0]
    finally:
        connection.close()

    coverage = (indexed_for_product / total * 100.0) if total else 0.0
    print(f"Product ID: {args.product_id}")
    print(f"Product reviews with text: {total:,}")
    print(f"Product reviews in semantic index: {indexed_for_product:,}")
    print(f"Product index coverage: {coverage:.2f}%")
    print(f"Total indexed reviews: {len(indexed_ids):,}")
    print(f"Sampling metadata: {metadata.get('sampling', 'not recorded')}")


if __name__ == "__main__":
    main()

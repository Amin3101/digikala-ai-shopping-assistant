
import argparse

from src import config
from src.vector_index import ReviewVectorIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100_000, help="Maximum reviews to embed (default: 100000)")
    parser.add_argument("--batch-size", type=int, default=128, help="Embedding batch size (default: 128)")
    parser.add_argument(
        "--sampling", choices=("systematic", "first"), default="systematic",
        help="systematic samples across the full review ID range; first keeps legacy oldest-first behavior",
    )
    args = parser.parse_args()

    vector_index = ReviewVectorIndex()
    vector_index.build(
        db_path=config.ASSISTANT_DB,
        product_id=None,
        limit=args.limit,
        batch_size=args.batch_size,
        sampling=args.sampling,
    )


if __name__ == "__main__":
    main()

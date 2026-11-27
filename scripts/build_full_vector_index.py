
import argparse

from src import config
from src.full_vector_index import FullReviewVectorIndexBuilder, DEFAULT_OUTPUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(config.ASSISTANT_DB))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-sample-size", type=int, default=100_000)
    parser.add_argument("--nlist", type=int, default=2048)
    parser.add_argument("--pq-m", type=int, default=48)
    parser.add_argument("--nbits", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=250_000)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    builder = FullReviewVectorIndexBuilder()
    builder.build(
        db_path=args.db,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        train_sample_size=args.train_sample_size,
        nlist=args.nlist,
        pq_m=args.pq_m,
        nbits=args.nbits,
        checkpoint_every=args.checkpoint_every,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()

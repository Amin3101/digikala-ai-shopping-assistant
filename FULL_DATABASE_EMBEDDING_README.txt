FULL REVIEW DATABASE EMBEDDING

This adds a separate, compressed FAISS IVF-PQ index for every non-empty review.
The existing processed/embeddings index is not overwritten and remains available
as the 100K baseline.

Build from the project root:

  python -m scripts.build_full_vector_index --batch-size 64 --checkpoint-every 250000

Default output:
  processed/embeddings_full/

The builder:
- counts all non-empty review texts;
- takes a deterministic reservoir sample to train IVF-PQ;
- streams SQLite rows in batches (does not fetch all reviews into RAM);
- writes periodic resumable checkpoints;
- stores aligned review IDs;
- validates final FAISS count against the database count.

Resume by running the same command again. Do not delete the checkpoint files
inside processed/embeddings_full while a build is incomplete.

To use the full index for assistant queries in the current PowerShell session:

  $env:SHOP_VECTOR_INDEX_DIR = "processed/embeddings_full"

To return to the old 100K index:

  Remove-Item Env:SHOP_VECTOR_INDEX_DIR

The full index uses IVF-PQ compression (384 dimensions, 48 subquantizers,
8 bits per subquantizer by default). This keeps the index much smaller than an
exact float32 flat index, but it is approximate. Its retrieval quality must be
measured against the 100K baseline and an exact small-sample reference before
we treat it as the final retrieval configuration.

Do not change the embedding model between index construction and query time.


from pathlib import Path
import duckdb
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path(
    r"E:\Quera ML\Project 3\Digikala_Part1_Fixed"
    r"\processed_full\comments_clean.parquet"
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

print("Dataset found:", DATA_PATH)
print(f"File size: {DATA_PATH.stat().st_size / 1024**3:.2f} GB")

# ==========================================
# CONNECT TO DUCKDB
# ==========================================

con = duckdb.connect()

con.execute("SET threads = 4")

escaped_path = str(DATA_PATH).replace("\\", "/").replace("'", "''")

con.execute(f"""
    CREATE VIEW comments AS
    SELECT *
    FROM read_parquet('{escaped_path}')
""")

# ==========================================
# 1. SCHEMA
# ==========================================

print("\n" + "=" * 60)
print("1. DATASET SCHEMA")
print("=" * 60)

schema = con.execute(
    "DESCRIBE comments"
).df()

print(schema[["column_name", "column_type"]].to_string(index=False))

# ==========================================
# 2. GENERAL STATISTICS
# ==========================================

print("\n" + "=" * 60)
print("2. GENERAL STATISTICS")
print("=" * 60)

general_stats = con.execute("""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT id) AS unique_comment_ids,
        COUNT(DISTINCT product_id) AS unique_products,
        COUNT(*) FILTER (WHERE id IS NULL) AS null_ids,
        COUNT(*) FILTER (WHERE product_id IS NULL) AS null_product_ids
    FROM comments
""").df()

print(general_stats.to_string(index=False))

# ==========================================
# 3. LABEL DISTRIBUTION
# ==========================================

print("\n" + "=" * 60)
print("3. RECOMMENDATION STATUS DISTRIBUTION")
print("=" * 60)

label_distribution = con.execute("""
    SELECT
        COALESCE(recommendation_status, '<NULL>') AS label,
        COUNT(*) AS sample_count
    FROM comments
    GROUP BY recommendation_status
    ORDER BY sample_count DESC
""").df()

label_distribution["percentage"] = (
    label_distribution["sample_count"]
    / label_distribution["sample_count"].sum()
    * 100
)

print(label_distribution.to_string(index=False))

label_distribution.to_csv(
    OUTPUT_DIR / "label_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 4. TEXT QUALITY
# ==========================================

print("\n" + "=" * 60)
print("4. TEXT QUALITY")
print("=" * 60)

text_stats = con.execute("""
    SELECT
        COUNT(*) FILTER (
            WHERE review_text IS NULL
               OR TRIM(review_text) = ''
        ) AS empty_review_text,

        COUNT(*) FILTER (
            WHERE title IS NULL OR TRIM(title) = ''
        ) AS empty_titles,

        COUNT(*) FILTER (
            WHERE body IS NULL OR TRIM(body) = ''
        ) AS empty_bodies,

        ROUND(AVG(LENGTH(review_text)), 2)
            AS avg_text_length,

        MEDIAN(LENGTH(review_text))
            AS median_text_length,

        APPROX_QUANTILE(LENGTH(review_text), 0.90)
            AS p90_text_length,

        APPROX_QUANTILE(LENGTH(review_text), 0.99)
            AS p99_text_length,

        MAX(LENGTH(review_text))
            AS max_text_length

    FROM comments
""").df()

print(text_stats.to_string(index=False))

# ==========================================
# 5. INVALID LABELS
# ==========================================

print("\n" + "=" * 60)
print("5. LABEL VALIDITY")
print("=" * 60)

invalid_labels = con.execute("""
    SELECT
        recommendation_status,
        COUNT(*) AS count
    FROM comments
    WHERE recommendation_status IS NOT NULL
      AND recommendation_status NOT IN (
          'recommended',
          'not_recommended',
          'no_idea'
      )
    GROUP BY recommendation_status
""").df()

if invalid_labels.empty:
    print("No invalid labels found.")
else:
    print(invalid_labels.to_string(index=False))

# ==========================================
# 6. DUPLICATE IDS
# ==========================================

print("\n" + "=" * 60)
print("6. DUPLICATE COMMENT IDS")
print("=" * 60)

duplicate_stats = con.execute("""
    SELECT
        COUNT(*) - COUNT(DISTINCT id)
            AS extra_rows_from_duplicate_ids,

        COUNT(*) FILTER (
            WHERE id IN (
                SELECT id
                FROM comments
                GROUP BY id
                HAVING COUNT(*) > 1
            )
        ) AS rows_with_duplicate_ids

    FROM comments
""").df()

print(duplicate_stats.to_string(index=False))

# ==========================================
# 7. REVIEW RECORD KEY
# ==========================================

print("\n" + "=" * 60)
print("7. REVIEW RECORD KEY CHECK")
print("=" * 60)

key_stats = con.execute("""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(review_record_key) AS non_null_keys,
        COUNT(DISTINCT review_record_key) AS unique_keys,
        COUNT(*) - COUNT(DISTINCT review_record_key)
            AS duplicate_key_rows
    FROM comments
""").df()

print(key_stats.to_string(index=False))

# ==========================================
# 8. SAVE REPORT
# ==========================================

general_stats.to_csv(
    OUTPUT_DIR / "general_stats.csv",
    index=False
)

text_stats.to_csv(
    OUTPUT_DIR / "text_stats.csv",
    index=False
)

schema.to_csv(
    OUTPUT_DIR / "dataset_schema.csv",
    index=False
)

duplicate_stats.to_csv(
    OUTPUT_DIR / "duplicate_stats.csv",
    index=False
)

key_stats.to_csv(
    OUTPUT_DIR / "record_key_stats.csv",
    index=False
)

print("\n" + "=" * 60)
print("DATA AUDIT COMPLETED")
print("Reports saved in:", OUTPUT_DIR.resolve())
print("=" * 60)

con.close()

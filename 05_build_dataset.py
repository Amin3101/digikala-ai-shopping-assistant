
from pathlib import Path
import duckdb
import pandas as pd

# ==========================================
# CONFIG
# ==========================================

BASE = Path(__file__).resolve().parent

DATA = BASE.parent / "processed_full" / "comments_clean.parquet"

OUT = BASE / "outputs"
SPLIT_DIR = OUT / "splits"

OUT.mkdir(exist_ok=True)
SPLIT_DIR.mkdir(exist_ok=True)

PURITY_THRESHOLD = 0.90

if not DATA.exists():
    raise FileNotFoundError(DATA)

con = duckdb.connect()
con.execute("SET threads = 4")

data_path = str(DATA).replace("\\", "/").replace("'", "''")

con.execute(f"""
CREATE VIEW comments AS
SELECT * FROM read_parquet('{data_path}')
""")

# ==========================================
# 1. IDENTIFY CONFLICTING IDS
# ==========================================

print("Step 1: Checking duplicate IDs...")

con.execute("""
CREATE TEMP TABLE id_stats AS
SELECT
    id,
    COUNT(*) AS row_count,

    COUNT(DISTINCT COALESCE(review_text, '__NULL__'))
        AS text_variants,

    COUNT(DISTINCT COALESCE(
        recommendation_status, '__NULL__'
    )) AS label_variants,

    COUNT(DISTINCT COALESCE(product_id, -1))
        AS product_variants

FROM comments
GROUP BY id
""")

con.execute("""
CREATE TEMP TABLE id_conflicts AS
SELECT *
FROM id_stats
WHERE row_count > 1
AND (
    text_variants > 1
    OR label_variants > 1
    OR product_variants > 1
)
""")

# ==========================================
# 2. DEDUPLICATE IDS
# ==========================================

print("Step 2: Deduplicating consistent IDs...")

con.execute("""
CREATE TEMP TABLE id_deduped AS
SELECT c.*
FROM comments c

WHERE NOT EXISTS (
    SELECT 1
    FROM id_conflicts x
    WHERE x.id = c.id
)

QUALIFY ROW_NUMBER() OVER (
    PARTITION BY c.id
    ORDER BY c.review_record_key
) = 1
""")

# ==========================================
# 3. FILTER AND NORMALIZE TEXT
# ==========================================

print("Step 3: Preparing review text...")

con.execute(r"""
CREATE TEMP TABLE eligible AS

WITH normalized AS (

    SELECT
        id,
        product_id,
        review_text AS original_review_text,

        regexp_replace(
            replace(
                replace(
                    replace(
                        TRIM(review_text),
                        'ي', 'ی'
                    ),
                    'ك', 'ک'
                ),
                '‌', ' '
            ),
            '\s+', ' ', 'g'
        ) AS text_key,

        recommendation_status AS label,
        rate,
        is_buyer,
        created_at_gregorian,
        review_record_key

    FROM id_deduped

    WHERE recommendation_status IN (
        'recommended',
        'not_recommended',
        'no_idea'
    )

    AND review_text IS NOT NULL
    AND TRIM(review_text) <> ''
)

SELECT *
FROM normalized
WHERE text_key <> ''
""")

# ==========================================
# 4. CALCULATE TEXT PURITY
# ==========================================

print("Step 4: Calculating label purity...")

con.execute("""
CREATE TEMP TABLE text_groups AS

WITH counts AS (

    SELECT
        text_key,
        COUNT(*) AS total_rows,

        SUM(CASE WHEN label = 'recommended'
            THEN 1 ELSE 0 END) AS recommended_count,

        SUM(CASE WHEN label = 'not_recommended'
            THEN 1 ELSE 0 END) AS not_recommended_count,

        SUM(CASE WHEN label = 'no_idea'
            THEN 1 ELSE 0 END) AS no_idea_count

    FROM eligible
    GROUP BY text_key
)

SELECT
    *,

    CASE
        WHEN recommended_count >= not_recommended_count
         AND recommended_count >= no_idea_count
            THEN 'recommended'

        WHEN not_recommended_count >= no_idea_count
            THEN 'not_recommended'

        ELSE 'no_idea'
    END AS majority_label,

    GREATEST(
        recommended_count,
        not_recommended_count,
        no_idea_count
    ) AS majority_count,

    GREATEST(
        recommended_count,
        not_recommended_count,
        no_idea_count
    ) * 1.0 / total_rows AS purity,

    (
        CASE WHEN recommended_count > 0 THEN 1 ELSE 0 END
        +
        CASE WHEN not_recommended_count > 0 THEN 1 ELSE 0 END
        +
        CASE WHEN no_idea_count > 0 THEN 1 ELSE 0 END
    ) AS label_count

FROM counts
""")

# ==========================================
# 5. APPLY CLEANING POLICY
# ==========================================

print("Step 5: Applying 90% purity threshold...")

con.execute(f"""
CREATE TEMP TABLE final_dataset AS

SELECT
    e.id,
    e.product_id,

    e.text_key AS text,
    e.original_review_text,

    e.label,
    e.rate,
    e.is_buyer,
    e.created_at_gregorian,
    e.review_record_key,

    g.total_rows AS text_group_size,
    g.purity,

    CASE
        WHEN hash(e.text_key || '|digikala-p3-v1') % 100 < 80
            THEN 'train'

        WHEN hash(e.text_key || '|digikala-p3-v1') % 100 < 90
            THEN 'validation'

        ELSE 'test'
    END AS split

FROM eligible e

JOIN text_groups g
    ON e.text_key = g.text_key

WHERE g.purity >= {PURITY_THRESHOLD}
  AND e.label = g.majority_label
""")

# ==========================================
# 6. DATASET SUMMARY
# ==========================================

print("Step 6: Generating summary...")

def scalar(query):
    return con.execute(query).fetchone()[0]

summary = {
    "raw_rows": scalar("SELECT COUNT(*) FROM comments"),

    "conflicting_id_groups": scalar(
        "SELECT COUNT(*) FROM id_conflicts"
    ),

    "rows_in_conflicting_ids": scalar(
        "SELECT COALESCE(SUM(row_count), 0) FROM id_conflicts"
    ),

    "deduplicated_rows": scalar(
        "SELECT COUNT(*) FROM id_deduped"
    ),

    "eligible_rows": scalar(
        "SELECT COUNT(*) FROM eligible"
    ),

    "unique_text_groups": scalar(
        "SELECT COUNT(*) FROM text_groups"
    ),

    "final_rows": scalar(
        "SELECT COUNT(*) FROM final_dataset"
    ),

    "final_unique_texts": scalar(
        "SELECT COUNT(DISTINCT text) FROM final_dataset"
    ),
}

low_purity = scalar(f"""
SELECT COALESCE(SUM(total_rows), 0)
FROM text_groups
WHERE label_count > 1
AND purity < {PURITY_THRESHOLD}
""")

minority = scalar(f"""
SELECT COALESCE(SUM(total_rows - majority_count), 0)
FROM text_groups
WHERE label_count > 1
AND purity >= {PURITY_THRESHOLD}
""")

summary["dropped_low_purity_rows"] = low_purity
summary["dropped_minority_rows"] = minority

pd.DataFrame([summary]).to_csv(
    OUT / "final_cleaning_summary.csv",
    index=False
)

print(pd.DataFrame([summary]).to_string(index=False))

# ==========================================
# 7. SPLIT DISTRIBUTION
# ==========================================

split_summary = con.execute("""
SELECT
    split,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT text) AS unique_texts,

    SUM(CASE WHEN label = 'recommended'
        THEN 1 ELSE 0 END) AS recommended,

    SUM(CASE WHEN label = 'not_recommended'
        THEN 1 ELSE 0 END) AS not_recommended,

    SUM(CASE WHEN label = 'no_idea'
        THEN 1 ELSE 0 END) AS no_idea

FROM final_dataset
GROUP BY split

ORDER BY CASE split
    WHEN 'train' THEN 1
    WHEN 'validation' THEN 2
    WHEN 'test' THEN 3
END
""").df()

print("\nSPLIT DISTRIBUTION")
print(split_summary.to_string(index=False))

split_summary.to_csv(
    OUT / "split_summary.csv",
    index=False
)

# ==========================================
# 8. LEAKAGE CHECK
# ==========================================

print("\nStep 8: Checking data leakage...")

leakage_count = scalar("""
SELECT COUNT(*)
FROM (
    SELECT text
    FROM final_dataset
    GROUP BY text
    HAVING COUNT(DISTINCT split) > 1
)
""")

duplicate_ids = scalar("""
SELECT COUNT(*) - COUNT(DISTINCT id)
FROM final_dataset
""")

print("Text leakage groups:", leakage_count)
print("Duplicate IDs:", duplicate_ids)

if leakage_count != 0:
    raise RuntimeError("Text leakage detected!")

if duplicate_ids != 0:
    raise RuntimeError("Duplicate IDs detected!")

# ==========================================
# 9. EXPORT SPLITS
# ==========================================

print("\nStep 9: Exporting Parquet files...")

for split_name in ["train", "validation", "test"]:

    output_path = SPLIT_DIR / f"{split_name}.parquet"

    if output_path.exists():
        output_path.unlink()

    escaped_output = str(output_path).replace(
        "\\", "/"
    ).replace("'", "''")

    con.execute(f"""
        COPY (
            SELECT
                id,
                product_id,
                text,
                original_review_text,
                label,
                review_record_key,
                text_group_size,
                purity
            FROM final_dataset
            WHERE split = '{split_name}'
        )
        TO '{escaped_output}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print(f"{split_name}: {output_path.stat().st_size / 1024**2:.2f} MB")

print("\n" + "=" * 60)
print("DATASET PREPARATION COMPLETED")
print("Output directory:", SPLIT_DIR.resolve())
print("Text leakage groups:", leakage_count)
print("=" * 60)

con.close()

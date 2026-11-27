
from pathlib import Path
import duckdb

# ==========================================
# CONFIG
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (
    BASE_DIR.parent
    / "processed_full"
    / "comments_clean.parquet"
)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET threads = 4")

path = str(DATA_PATH).replace("\\", "/").replace("'", "''")

con.execute(f"""
    CREATE VIEW comments AS
    SELECT *
    FROM read_parquet('{path}')
""")

# ==========================================
# 1. DUPLICATE ID ANALYSIS
# ==========================================

print("\n" + "=" * 65)
print("1. DUPLICATE ID ANALYSIS")
print("=" * 65)

id_summary = con.execute("""
    WITH duplicated AS (
        SELECT
            id,
            COUNT(*) AS row_count,
            COUNT(DISTINCT product_id) AS products,
            COUNT(DISTINCT review_text) AS texts,
            COUNT(DISTINCT recommendation_status) AS labels
        FROM comments
        GROUP BY id
        HAVING COUNT(*) > 1
    )
    SELECT
        COUNT(*) AS duplicated_id_groups,
        SUM(row_count) AS involved_rows,
        SUM(row_count - 1) AS extra_rows,
        COUNT(*) FILTER (WHERE products > 1)
            AS ids_with_multiple_products,
        COUNT(*) FILTER (WHERE texts > 1)
            AS ids_with_multiple_texts,
        COUNT(*) FILTER (WHERE labels > 1)
            AS ids_with_multiple_labels
    FROM duplicated
""").df()

print(id_summary.to_string(index=False))

id_examples = con.execute("""
    SELECT
        id,
        COUNT(*) AS row_count,
        COUNT(DISTINCT product_id) AS products,
        COUNT(DISTINCT review_text) AS texts,
        COUNT(DISTINCT recommendation_status) AS labels,
        STRING_AGG(
            DISTINCT recommendation_status,
            ', '
        ) AS label_values
    FROM comments
    GROUP BY id
    HAVING COUNT(*) > 1
    ORDER BY COUNT(*) DESC
    LIMIT 30
""").df()

print("\nDuplicate ID examples:")
print(id_examples.to_string(index=False))

id_examples.to_csv(
    OUTPUT_DIR / "duplicate_id_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 2. EXACT TEXT DUPLICATE ANALYSIS
# ==========================================

print("\n" + "=" * 65)
print("2. EXACT TEXT DUPLICATE ANALYSIS")
print("=" * 65)

text_summary = con.execute("""
    WITH grouped AS (
        SELECT
            review_text,
            COUNT(*) AS row_count,
            COUNT(DISTINCT recommendation_status) AS labels,
            COUNT(DISTINCT product_id) AS products
        FROM comments
        WHERE recommendation_status IN (
            'recommended',
            'not_recommended',
            'no_idea'
        )
          AND review_text IS NOT NULL
          AND TRIM(review_text) <> ''
        GROUP BY review_text
        HAVING COUNT(*) > 1
    )
    SELECT
        COUNT(*) AS duplicate_text_groups,
        SUM(row_count) AS involved_rows,
        SUM(row_count - 1) AS extra_rows,
        COUNT(*) FILTER (WHERE labels > 1)
            AS conflicting_label_groups,
        COUNT(*) FILTER (WHERE products > 1)
            AS multi_product_groups
    FROM grouped
""").df()

print(text_summary.to_string(index=False))

# ==========================================
# 3. CONFLICTING TEXT EXAMPLES
# ==========================================

print("\n" + "=" * 65)
print("3. CONFLICTING LABEL EXAMPLES")
print("=" * 65)

conflict_examples = con.execute("""
    SELECT
        review_text,
        COUNT(*) AS row_count,
        COUNT(DISTINCT recommendation_status) AS label_count,
        STRING_AGG(
            DISTINCT recommendation_status,
            ', '
        ) AS labels,
        COUNT(DISTINCT product_id) AS products
    FROM comments
    WHERE recommendation_status IN (
        'recommended',
        'not_recommended',
        'no_idea'
    )
      AND review_text IS NOT NULL
      AND TRIM(review_text) <> ''
    GROUP BY review_text
    HAVING COUNT(DISTINCT recommendation_status) > 1
    ORDER BY COUNT(*) DESC
    LIMIT 50
""").df()

print(conflict_examples.to_string(index=False))

conflict_examples.to_csv(
    OUTPUT_DIR / "conflicting_text_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 4. SAME TEXT, DIFFERENT PRODUCTS
# ==========================================

print("\n" + "=" * 65)
print("4. SAME TEXT ACROSS PRODUCTS")
print("=" * 65)

multi_product_examples = con.execute("""
    SELECT
        review_text,
        COUNT(*) AS row_count,
        COUNT(DISTINCT product_id) AS product_count,
        COUNT(DISTINCT recommendation_status) AS label_count
    FROM comments
    WHERE recommendation_status IN (
        'recommended',
        'not_recommended',
        'no_idea'
    )
      AND review_text IS NOT NULL
      AND TRIM(review_text) <> ''
    GROUP BY review_text
    HAVING COUNT(DISTINCT product_id) > 1
    ORDER BY product_count DESC, row_count DESC
    LIMIT 30
""").df()

print(multi_product_examples.to_string(index=False))

multi_product_examples.to_csv(
    OUTPUT_DIR / "multi_product_text_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 5. EMPTY TEXT WITH VALID LABELS
# ==========================================

print("\n" + "=" * 65)
print("5. EMPTY TEXT WITH VALID LABELS")
print("=" * 65)

empty_labeled = con.execute("""
    SELECT
        recommendation_status,
        COUNT(*) AS count
    FROM comments
    WHERE recommendation_status IN (
        'recommended',
        'not_recommended',
        'no_idea'
    )
      AND (
          review_text IS NULL
          OR TRIM(review_text) = ''
      )
    GROUP BY recommendation_status
""").df()

print(empty_labeled.to_string(index=False))

# ==========================================
# SAVE SUMMARY
# ==========================================

id_summary.to_csv(
    OUTPUT_DIR / "duplicate_id_summary.csv",
    index=False
)

text_summary.to_csv(
    OUTPUT_DIR / "duplicate_text_summary.csv",
    index=False
)

empty_labeled.to_csv(
    OUTPUT_DIR / "empty_labeled_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("DUPLICATE AUDIT COMPLETED")
print("Output:", OUTPUT_DIR.resolve())
print("=" * 65)

con.close()

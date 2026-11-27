
from pathlib import Path
import duckdb

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "processed_full" / "comments_clean.parquet"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

con = duckdb.connect()
con.execute("SET threads = 4")

path = str(DATA).replace("\\", "/").replace("'", "''")

con.execute(f"""
CREATE VIEW comments AS
SELECT * FROM read_parquet('{path}')
""")

# 1. All duplicate ID records
duplicate_ids = con.execute("""
WITH stats AS (
    SELECT
        id,
        COUNT(*) AS row_count,
        COUNT(DISTINCT review_text) AS text_count,
        COUNT(DISTINCT recommendation_status) AS label_count
    FROM comments
    GROUP BY id
    HAVING COUNT(*) > 1
)
SELECT
    s.id,
    s.row_count,
    s.text_count,
    s.label_count,
    c.product_id,
    c.title,
    c.body,
    c.review_text,
    c.recommendation_status,
    c.rate,
    c.created_at
FROM stats s
JOIN comments c ON s.id = c.id
ORDER BY s.id
""").df()

duplicate_ids.to_csv(
    OUT / "duplicate_id_details.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Conflicting text groups
conflicts = con.execute("""
SELECT
    review_text,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT product_id) AS products,
    SUM(CASE WHEN recommendation_status = 'recommended'
        THEN 1 ELSE 0 END) AS recommended_count,
    SUM(CASE WHEN recommendation_status = 'not_recommended'
        THEN 1 ELSE 0 END) AS not_recommended_count,
    SUM(CASE WHEN recommendation_status = 'no_idea'
        THEN 1 ELSE 0 END) AS no_idea_count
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
ORDER BY total_rows DESC
""").df()

conflicts.to_csv(
    OUT / "ambiguous_text_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDuplicate ID details:", len(duplicate_ids))
print("Ambiguous text groups:", len(conflicts))
print("Rows in ambiguous groups:", conflicts["total_rows"].sum())

print("\nTop ambiguous groups:")
print(conflicts.head(20).to_string(index=False))

print("\nFiles saved in:", OUT.resolve())

con.close()

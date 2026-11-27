
from pathlib import Path
import duckdb
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "processed_full" / "comments_clean.parquet"
OUT = BASE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET threads = 4")

path = str(DATA).replace("\\", "/").replace("'", "''")

con.execute(f"""
CREATE VIEW comments AS
SELECT * FROM read_parquet('{path}')
""")

# 1. Analyze duplicate IDs
con.execute("""
CREATE TEMP TABLE id_stats AS
SELECT
    id,
    COUNT(*) AS row_count,
    COUNT(DISTINCT COALESCE(review_text, '__NULL__'))
        AS text_variants,
    COUNT(DISTINCT COALESCE(recommendation_status, '__NULL__'))
        AS label_variants,
    COUNT(DISTINCT product_id) AS product_variants
FROM comments
GROUP BY id
""")

id_summary = con.execute("""
SELECT
    COUNT(*) FILTER (WHERE row_count > 1)
        AS duplicate_id_groups,

    SUM(row_count - 1) FILTER (WHERE row_count > 1)
        AS extra_rows,

    COUNT(*) FILTER (
        WHERE row_count > 1
        AND (
            text_variants > 1
            OR label_variants > 1
            OR product_variants > 1
        )
    ) AS conflicting_id_groups,

    SUM(row_count) FILTER (
        WHERE row_count > 1
        AND (
            text_variants > 1
            OR label_variants > 1
            OR product_variants > 1
        )
    ) AS rows_in_conflicting_ids,

    COUNT(*) FILTER (
        WHERE row_count > 1 AND text_variants > 1
    ) AS ids_with_multiple_texts,

    COUNT(*) FILTER (
        WHERE row_count > 1 AND label_variants > 1
    ) AS ids_with_multiple_labels

FROM id_stats
""").df()

print("\nID CONFLICT SUMMARY")
print(id_summary.to_string(index=False))

id_summary.to_csv(
    OUT / "id_conflict_summary.csv",
    index=False
)

# Save conflicting ID examples
id_examples = con.execute("""
SELECT *
FROM id_stats
WHERE row_count > 1
AND (
    text_variants > 1
    OR label_variants > 1
    OR product_variants > 1
)
ORDER BY row_count DESC
""").df()

id_examples.to_csv(
    OUT / "id_conflict_examples.csv",
    index=False
)

# 2. Remove conflicting IDs temporarily
# Deduplicate consistent IDs by keeping one row

con.execute("""
CREATE TEMP TABLE id_deduped AS
SELECT *
FROM comments c
WHERE NOT EXISTS (
    SELECT 1
    FROM id_stats s
    WHERE s.id = c.id
    AND (
        s.text_variants > 1
        OR s.label_variants > 1
        OR s.product_variants > 1
    )
)
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY id
    ORDER BY review_record_key
) = 1
""")

# 3. Prepare normalized text groups

con.execute(r"""
CREATE TEMP TABLE text_groups AS

WITH eligible AS (
    SELECT
        recommendation_status AS label,

        regexp_replace(
            replace(
                replace(
                    replace(TRIM(review_text), 'ي', 'ی'),
                    'ك', 'ک'
                ),
                '‌', ' '
            ),
            '\s+', ' ', 'g'
        ) AS text_key

    FROM id_deduped

    WHERE recommendation_status IN (
        'recommended',
        'not_recommended',
        'no_idea'
    )
    AND review_text IS NOT NULL
    AND TRIM(review_text) <> ''
),

counts AS (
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
    WHERE text_key <> ''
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

    (
        CASE WHEN recommended_count > 0 THEN 1 ELSE 0 END
        +
        CASE WHEN not_recommended_count > 0 THEN 1 ELSE 0 END
        +
        CASE WHEN no_idea_count > 0 THEN 1 ELSE 0 END
    ) AS label_count,

    GREATEST(
        recommended_count,
        not_recommended_count,
        no_idea_count
    ) * 1.0 / total_rows AS purity

FROM counts
""")

# 4. General statistics

base_stats = con.execute("""
SELECT
    SUM(total_rows) AS eligible_rows,
    COUNT(*) AS unique_text_groups,

    COUNT(*) FILTER (
        WHERE label_count = 1
    ) AS consistent_text_groups,

    SUM(total_rows) FILTER (
        WHERE label_count = 1
    ) AS consistent_rows,

    COUNT(*) FILTER (
        WHERE label_count > 1
    ) AS ambiguous_text_groups,

    SUM(total_rows) FILTER (
        WHERE label_count > 1
    ) AS ambiguous_rows

FROM text_groups
""").df()

print("\nTEXT GROUP STATISTICS")
print(base_stats.to_string(index=False))

# 5. Compare purity thresholds

results = []

for threshold in [0.90, 0.95, 0.98, 1.00]:

    t = f"{threshold:.2f}"

    result = con.execute(f"""
    SELECT
        {t} AS purity_threshold,

        SUM(
            CASE
                WHEN label_count = 1
                    THEN total_rows
                WHEN purity >= {t}
                    THEN GREATEST(
                        recommended_count,
                        not_recommended_count,
                        no_idea_count
                    )
                ELSE 0
            END
        ) AS kept_rows,

        COUNT(*) FILTER (
            WHERE label_count = 1 OR purity >= {t}
        ) AS kept_groups,

        SUM(
            CASE
                WHEN label_count > 1 AND purity < {t}
                    THEN total_rows
                ELSE 0
            END
        ) AS dropped_low_purity_rows,

        SUM(
            CASE
                WHEN label_count > 1 AND purity >= {t}
                    THEN total_rows - GREATEST(
                        recommended_count,
                        not_recommended_count,
                        no_idea_count
                    )
                ELSE 0
            END
        ) AS dropped_minority_rows,

        SUM(
            CASE
                WHEN label_count = 1
                  OR (purity >= {t}
                      AND majority_label = 'recommended')
                THEN recommended_count
                ELSE 0
            END
        ) AS recommended,

        SUM(
            CASE
                WHEN label_count = 1
                  OR (purity >= {t}
                      AND majority_label = 'not_recommended')
                THEN not_recommended_count
                ELSE 0
            END
        ) AS not_recommended,

        SUM(
            CASE
                WHEN label_count = 1
                  OR (purity >= {t}
                      AND majority_label = 'no_idea')
                THEN no_idea_count
                ELSE 0
            END
        ) AS no_idea

    FROM text_groups
    """).df()

    results.append(result)

comparison = pd.concat(results, ignore_index=True)

comparison["retention_percentage"] = (
    comparison["kept_rows"]
    / base_stats["eligible_rows"].iloc[0]
    * 100
)

print("\nPURITY POLICY COMPARISON")
print(comparison.round(2).to_string(index=False))

comparison.to_csv(
    OUT / "purity_policy_comparison.csv",
    index=False
)

# 6. Purity distribution

purity_distribution = con.execute("""
SELECT
    CASE
        WHEN label_count = 1 THEN 'Single label'
        WHEN purity >= 0.99 THEN '99-100%'
        WHEN purity >= 0.95 THEN '95-99%'
        WHEN purity >= 0.90 THEN '90-95%'
        WHEN purity >= 0.75 THEN '75-90%'
        ELSE 'Below 75%'
    END AS purity_band,

    COUNT(*) AS groups,
    SUM(total_rows) AS rows

FROM text_groups
GROUP BY purity_band
ORDER BY groups DESC
""").df()

purity_distribution.to_csv(
    OUT / "purity_distribution.csv",
    index=False
)

print("\nPURITY DISTRIBUTION")
print(purity_distribution.to_string(index=False))

print("\nAll reports saved in:", OUT.resolve())

con.close()

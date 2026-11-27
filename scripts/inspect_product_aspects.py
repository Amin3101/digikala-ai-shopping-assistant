
import sqlite3

DB_PATH = "processed/assistant.db"
PRODUCT_ID = "5715766"

db = sqlite3.connect(DB_PATH)

print("=== ASPECT DISTRIBUTION ===")

rows = db.execute(
    """
    SELECT sign, COUNT(*), COUNT(DISTINCT rid)
    FROM aspect
    WHERE pid = ?
    GROUP BY sign
    """,
    (PRODUCT_ID,)
).fetchall()

for sign, count, review_count in rows:
    print(
        f"{sign}: {count} aspect records "
        f"across {review_count} reviews"
    )

print("\n=== DISADVANTAGES ===")

rows = db.execute(
    """
    SELECT
        a.rid,
        r.status,
        a.topic,
        a.phrase
    FROM aspect a
    LEFT JOIN review r ON r.id = a.rid
    WHERE a.pid = ?
      AND a.sign = 'disadvantages'
    ORDER BY a.rid
    LIMIT 50
    """,
    (PRODUCT_ID,)
).fetchall()

for rid, status, topic, phrase in rows:
    print(f"\nReview ID: {rid}")
    print(f"Status: {status}")
    print(f"Topic: {topic}")
    print(f"Phrase: {phrase}")

print("\n=== ADVANTAGES ===")

rows = db.execute(
    """
    SELECT topic, COUNT(*)
    FROM aspect
    WHERE pid = ?
      AND sign = 'advantages'
    GROUP BY topic
    ORDER BY COUNT(*) DESC
    LIMIT 15
    """,
    (PRODUCT_ID,)
).fetchall()

for topic, count in rows:
    print(f"{topic}: {count}")

db.close()

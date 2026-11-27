
import sqlite3

DB_PATH = "processed/assistant.db"
PRODUCT_ID = "5715766"

db = sqlite3.connect(DB_PATH)

               
total = db.execute(
    "SELECT COUNT(*) FROM review WHERE pid = ?",
    (PRODUCT_ID,)
).fetchone()[0]

print(f"Total reviews: {total}")

                            
print("\nStatus distribution:")

statuses = db.execute(
    """
    SELECT status, COUNT(*)
    FROM review
    WHERE pid = ?
    GROUP BY status
    """,
    (PRODUCT_ID,)
).fetchall()

for status, count in statuses:
    print(f"{status}: {count}")

                  
print("\nNegative reviews:")

negative_reviews = db.execute(
    """
    SELECT id, status, quote
    FROM review
    WHERE pid = ?
      AND status = ?
    LIMIT 20
    """,
    (PRODUCT_ID, "not_recommended")
).fetchall()

for review_id, status, quote in negative_reviews:
    print(f"\nReview ID: {review_id}")
    print(f"Status: {status}")
    print(f"Review: {quote}")

db.close()

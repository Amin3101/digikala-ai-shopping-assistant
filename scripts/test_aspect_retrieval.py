
import sqlite3

from src.hybrid_retrieval import retrieve_aspect_reviews

db = sqlite3.connect("processed/assistant.db")

product_id = "5715766"

for sign in ["disadvantages", "advantages"]:

    print("\n" + "=" * 70)
    print(f"ASPECT TYPE: {sign}")
    print("=" * 70)

    results = retrieve_aspect_reviews(
        db,
        product_id,
        sign=sign,
        limit=20,
    )

    for item in results:
        print(f"\nReview ID: {item['review_id']}")
        print(f"Status: {item['status']}")
        print(f"Topics: {item['topics']}")
        print(f"Aspect phrases: {item['aspect_phrases']}")
        print(f"Review: {item['quote']}")

db.close()
 
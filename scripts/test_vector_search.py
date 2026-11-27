
import sqlite3

from src.vector_index import ReviewVectorIndex

DB_PATH = "processed/assistant.db"


def main():
    vector_index = ReviewVectorIndex().load()

    queries = [
        "باتری گوشی خیلی زود خالی می‌شود",
        "کیفیت ساخت این محصول خوب نیست",
        "ارسال سفارش خیلی طول کشید",
        "قیمت محصول نسبت به کیفیت آن بالاست",
    ]

    db = sqlite3.connect(DB_PATH)

    for query in queries:
        results = vector_index.search(query, top_k=5)

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        for result in results:
            row = db.execute(
                """
                SELECT pid, quote
                FROM review
                WHERE id = ?
                """,
                (result["review_id"],)
            ).fetchone()

            if row:
                pid, quote = row

                print(f"\nReview ID: {result['review_id']}")
                print(f"Product ID: {pid}")
                print(f"Similarity: {result['similarity']:.4f}")
                print(f"Review: {quote[:300]}")

    db.close()


if __name__ == "__main__":
    main()

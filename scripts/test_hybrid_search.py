
from src.database import Database
from src.vector_index import ReviewVectorIndex

from src.hybrid_retrieval import (
    retrieve_hybrid_reviews,
    get_product_review_statistics,
    detect_retrieval_intent,
    detect_topics,
)


PRODUCT_ID = "4077287"

QUERIES = [
    "مزایا و نقاط قوت این محصول چیست؟",
    "معایب و نقاط ضعف این محصول چیست؟",
    "کیفیت این محصول از نظر خریداران چگونه است؟",
    "آیا خریداران از خرید این محصول راضی هستند؟",
    "آیا این محصول ارزش خرید دارد؟",
    "آیا کیفیت محصول با قیمت آن تناسب دارد؟",
    "آیا بسته بندی و تعداد محصولات مناسب است؟",
    "آیا خریداران استفاده از این محصول را توصیه می‌کنند؟",
]


def print_statistics(db):
    print("\nPRODUCT REVIEW STATISTICS")
    print("=" * 80)

    stats = get_product_review_statistics(
        db.con,
        PRODUCT_ID,
    )

    print("Product ID:", stats["product_id"])
    print("Total reviews:", stats["total_reviews"])

    for status, count in stats["counts"].items():
        percentage = stats["percentages"][status]

        print(
            f"{status:20s}: "
            f"{count:5d} ({percentage:6.2f}%)"
        )


def test_query(db, vector_index, query):
    print("\n" + "=" * 90)
    print("QUERY:", query)
    print("INTENT:", detect_retrieval_intent(query))
    print("TOPICS:", detect_topics(query))
    print("=" * 90)

    results = retrieve_hybrid_reviews(
        db=db.con,
        vector_index=vector_index,
        product_id=PRODUCT_ID,
        query=query,
        limit=8,
        semantic_candidates=233,
    )

    if not results:
        print("No results found.")
        return

    for rank, item in enumerate(results, start=1):
        print("\n" + "-" * 80)

        print("Rank:", rank)
        print("Review ID:", item["review_id"])
        print("RRF score:", round(item["rrf_score"], 6))
        print("Status:", item["status"])

        print("FTS rank:", item["lexical_rank"])
        print("FAISS rank:", item["semantic_rank"])
        print("Similarity:", item["similarity"])

        print("Aspect rank:", item["aspect_rank"])
        print("Aspect bonus:", item["aspect_bonus"])
        print("Sentiment bonus:", item["sentiment_bonus"])

        print("Aspect topics:", item["aspect_topics"])
        print("Aspect phrases:", item["aspect_phrases"])

        print("\nReview text:")
        print(item["quote"])


def main():
    db = Database()

    try:
        vector_index = ReviewVectorIndex()
        vector_index.load()

        print_statistics(db)

        for query in QUERIES:
            test_query(
                db,
                vector_index,
                query,
            )

    finally:
        db.close()


if __name__ == "__main__":
    main()

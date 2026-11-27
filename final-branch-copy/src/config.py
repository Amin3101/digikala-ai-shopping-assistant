from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "Data"
PROCESSED_DIR = ROOT_DIR / "processed"

PRODUCTS_RAW = RAW_DIR / "digikala-products.csv"
COMMENTS_RAW = RAW_DIR / "digikala-comments.csv"
PRODUCTS_CLEAN = PROCESSED_DIR / "products_clean.parquet"
COMMENTS_CLEAN = PROCESSED_DIR / "comments_clean.parquet"

                                                                                           
ASSISTANT_DB = PROCESSED_DIR / "assistant.db"
                                                                               
SEARCH_DB = ASSISTANT_DB

RATING_SCALE = 100
SATISFIED_MIN_RATING = 80
QUERY_TO_DATA_PRICE_FACTOR = 10
MIN_BRAND_PRODUCTS = 10
REVIEW_SEARCH_LIMIT = 8

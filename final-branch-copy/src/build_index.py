
import pandas as pd

from src import config
from src.indexing import build_assistant_index


def main():
    for path in (config.PRODUCTS_CLEAN, config.COMMENTS_CLEAN):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m src.preprocess")

    print("Loading cleaned products:", config.PRODUCTS_CLEAN)
    products = pd.read_parquet(config.PRODUCTS_CLEAN)
    print("Loading cleaned reviews:", config.COMMENTS_CLEAN)
                                                                                          
    build_assistant_index(products, config.COMMENTS_CLEAN, config.ASSISTANT_DB)


if __name__ == "__main__":
    main()

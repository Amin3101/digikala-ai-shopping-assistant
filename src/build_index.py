import pandas as pd

from src import config
from src.indexing import build_search_index


def main():
    print("Loading", config.PRODUCTS_CLEAN)
    products = pd.read_parquet(config.PRODUCTS_CLEAN)
    build_search_index(products, config.SEARCH_DB)


if __name__ == "__main__":
    main()

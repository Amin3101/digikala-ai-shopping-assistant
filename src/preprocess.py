
import argparse
import ast

import jdatetime
import pandas as pd

from src import config
from src.text_processing import clean_text

MONTHS = {
    "فروردین": 1, "اردیبهشت": 2, "خرداد": 3, "تیر": 4, "مرداد": 5, "شهریور": 6,
    "مهر": 7, "آبان": 8, "آذر": 9, "دی": 10, "بهمن": 11, "اسفند": 12,
}
                                                                        
NO_ITEM = {"ندارد", "ندارم", "نداره", "هیچ", "هیچی", "-", "."}
MIN_SUBSTANTIVE_CHARS = 20


def map_unique(series, fn):
    """Apply fn once per distinct value (much faster on repetitive text columns)."""
    mapping = {v: fn(v) for v in series.dropna().unique()}
    return series.map(mapping)


def jalali_to_date(value):
    try:
        day, month, year = clean_text(value).split()
        return jdatetime.date(int(year), MONTHS[month], int(day)).togregorian()
    except Exception:
        return None


def parse_item_list(value):
    """"['a', 'b']" -> ['a', 'b'] with cleaning and placeholder removal."""
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value)
        items = list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    except (ValueError, SyntaxError):
        items = [value]
    items = [clean_text(i) for i in items]
    return [i for i in items if i and i not in NO_ITEM]


def clean_products(df):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates()
    n_exact = n0 - len(df)
    n_conflict = int(df["id"].duplicated().sum())                              
    df = df.drop_duplicates(subset="id", keep="first")
    df["title_fa_clean"] = map_unique(df["title_fa"], clean_text)
    print(f"products: {n0:,} -> {len(df):,} (exact dups {n_exact:,}, conflicting-id dups {n_conflict:,})")
    return df


def clean_comments(df, valid_product_ids=None):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates().drop_duplicates(subset="id", keep="first")

    if valid_product_ids is not None:
        before = len(df)
        df = df[df["product_id"].isin(valid_product_ids)]
        print(f"comments: dropped {before - len(df):,} with unknown product_id")

    df["created_at"] = pd.to_datetime(map_unique(df["created_at"], jalali_to_date))

    for col in ["title", "body"]:
        df[f"{col}_clean"] = map_unique(df[col], clean_text).fillna("")
    for col in ["advantages", "disadvantages"]:
        df[f"{col}_list"] = map_unique(df[col], parse_item_list)
        df[f"{col}_list"] = df[f"{col}_list"].map(lambda v: v if isinstance(v, list) else [])

                                                                                           
                                                                                              
    df["rate_clean"] = df["rate"].where(df["rate"].between(1, 5))
    df["body_len"] = df["body_clean"].str.len()
    df["is_substantive"] = df["body_len"] >= MIN_SUBSTANTIVE_CHARS
    print(f"comments: {n0:,} -> {len(df):,}; substantive: {df['is_substantive'].mean():.1%}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="read only the first N comment rows (fast dev run)")
    args = parser.parse_args()

    config.PROCESSED_DIR.mkdir(exist_ok=True)
    products = clean_products(pd.read_csv(config.PRODUCTS_RAW, low_memory=False))
    comments = pd.read_csv(config.COMMENTS_RAW, low_memory=False, nrows=args.sample)
    comments = clean_comments(comments, valid_product_ids=set(products["id"]))

    products.to_parquet(config.PRODUCTS_CLEAN, index=False, compression="snappy")
    comments.to_parquet(config.COMMENTS_CLEAN, index=False, compression="snappy")
    print("saved:", config.PRODUCTS_CLEAN, config.COMMENTS_CLEAN)


if __name__ == "__main__":
    main()

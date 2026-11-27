import pandas as pd

from src.preprocess import clean_comments, clean_products, jalali_to_date, parse_item_list


def test_jalali_conversion():
    assert str(jalali_to_date("23 شهریور 1402")) == "2023-09-14"
    assert jalali_to_date("garbage") is None


def test_parse_item_list_drops_placeholders():
    assert parse_item_list("['عالی ', 'ندارد', '']") == ["عالی"]
    assert parse_item_list(float("nan")) == []


def test_clean_products_dedup_and_title():
    df = pd.DataFrame({"id": [1, 1, 2], "title_fa": ["Galaxy A7", "Galaxy A7", "كيف"]})
    out = clean_products(df)
    assert len(out) == 2
    assert out.loc[out.id == 1, "title_fa_clean"].iloc[0] == "Galaxy A7"
    assert out.loc[out.id == 2, "title_fa_clean"].iloc[0] == "کیف"


def test_clean_comments_flags_and_rates():
    df = pd.DataFrame({
        "id": [1, 2, 3], "product_id": [10, 10, 99],
        "created_at": ["23 شهریور 1402", "bad date", "1 فروردین 1400"],
        "rate": [5.0, 2500.0, 0.0], "title": ["عالی", None, "x"],
        "body": ["خیلی خوب بود و کیفیتش عالی بود واقعا", None, "x"],
        "advantages": ["['ارزان']", None, None], "disadvantages": ["['ندارد']", None, None],
        "likes": [1, 0, 0],
    })
    out = clean_comments(df, valid_product_ids={10})
    assert out["id"].tolist() == [1, 2]                                              
    assert out["rate_clean"].isna().tolist() == [False, True]               
    assert out["is_substantive"].tolist() == [True, False]
    assert out["advantages_list"].iloc[0] == ["ارزان"] and out["disadvantages_list"].iloc[0] == []
    assert pd.isna(out["created_at"].iloc[1])

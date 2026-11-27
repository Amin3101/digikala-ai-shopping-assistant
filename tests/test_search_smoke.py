import pandas as pd
import pytest

from src.indexing import build_search_index
from src.product_search import ProductSearchEngine

ROWS = [
                                                         
    (1, "کیف دوشی نایک مدل Air 2023", "کیف و کوله", None, "نایک", 900_000, 90, 200),
    (2, "کیف دستی زنانه مدل Z", "کیف و کوله", None, "متفرقه", 300_000, 70, 5),
    (3, "کوله پشتی سفری مدل Trek", "کیف و کوله", None, "متفرقه", 1_500_000, 95, 400),
    (4, "چمدان سایز بزرگ مدل X", "چمدان", None, "متفرقه", 5_000_000, 85, 50),
    (5, "کیف بدون قیمت", "کیف و کوله", None, "متفرقه", 0, 99, 1000),
]


@pytest.fixture()
def engine(tmp_path):
    df = pd.DataFrame(ROWS, columns=["id", "title_fa_clean", "Category1", "Category2",
                                     "Brand", "Price", "Rate", "Rate_cnt"])
    db = build_search_index(df, tmp_path / "idx.db")
    eng = ProductSearchEngine(db, price_factor=1, min_brand_products=1)
    yield eng
    eng.close()


def test_latin_model_names_survive_indexing(engine):
    res = engine.search("Galaxy")                                                              
    assert res.empty
    assert engine.search("trek")["id"].tolist() == ["3"]


def test_price_filter_and_unpriced_excluded(engine):
    ids = engine.search("کیف زیر ۱ میلیون")["id"].tolist()
    assert "1" in ids and "2" in ids and "3" not in ids and "5" not in ids


def test_brand_filter(engine):
    assert engine.search("کیف نایک")["id"].tolist() == ["1"]


def test_cheapest_sort(engine):
    prices = engine.search("ارزان ترین کیف")["Price"].tolist()
    assert len(prices) > 1 and prices == sorted(prices)


def test_intent_words_do_not_pollute_text_search(engine):
                                                                        
    res = engine.search("ارزان ترین چمدان")
    assert res["id"].tolist() == ["4"]


def test_relaxation_when_filter_too_strict(engine):
    res = engine.search("کیف نایک راضی")                                          
    assert not res.empty
    res = engine.search("چمدان نایک")                                                    
    assert not res.empty and "brand" in res.attrs["relaxed"]

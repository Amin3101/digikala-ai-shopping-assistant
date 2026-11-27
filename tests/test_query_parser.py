from src import config
from src.query_parser import parse_query
from src.text_processing import normalize_text

CATS = [normalize_text(c) for c in ["کیف و کوله", "لباس زنانه", "چمدان", "پشتی", "ساعت مردانه"]]
BRANDS = [normalize_text(b) for b in ["نایک", "متفرقه", "27", "ال", "زیر", "شون"]]


def parse(q, factor=1):
    return parse_query(q, categories=CATS, brands=BRANDS, price_factor=factor)


def test_price_units_and_persian_digits():
    assert parse("کیف زیر ۲۰ میلیون")["max_price"] == 20_000_000
    assert parse("کیف بالای 500 هزار")["min_price"] == 500_000


def test_toman_to_data_unit_factor():
    assert parse("کیف زیر ۱ میلیون", factor=10)["max_price"] == 10_000_000
    assert config.QUERY_TO_DATA_PRICE_FACTOR in (1, 10)


def test_decimal_price():
    assert parse("کیف زیر ۲.۵ میلیون")["max_price"] == 2_500_000


def test_price_range():
    p = parse("کیف بین ۵ تا ۱۰ میلیون")
    assert (p["min_price"], p["max_price"]) == (5_000_000, 10_000_000)


def test_bare_small_number_is_not_a_price():
    p = parse("کیف نیاز 3 عدد")
    assert p["min_price"] is None and p["max_price"] is None


def test_brand_needs_whole_word_and_ignores_generic_or_numeric():
    assert parse("کیف نایک")["brand"] == normalize_text("نایک")
    assert parse("کیف متفرقه 27")["brand"] is None
    assert parse("کیف کاملا مناسب")["brand"] is None


def test_price_word_zir_is_not_a_brand():                                               
    p = parse("کیف زیر ۵۰۰ هزار")
    assert p["brand"] is None and p["max_price"] == 500_000


def test_common_word_suffix_is_not_a_brand():                               
    assert parse("وسیله سفر که نظر کاربران درباره‌شون خوب باشه")["brand"] is None


def test_partial_category_does_not_filter():                                               
    p = parse("کوله پشتی زیر ۱ میلیون")
    assert p["category"] is None and p["search_text"] == "کوله پشتی"


def test_category_is_hard_filter_when_it_is_all_that_is_left():
    p = parse("ارزان ترین چمدان")
    assert p["category"] == "چمدان" and p["search_text"] == "" and p["sort_by"] == "cheapest"
    p = parse("ساعت مردانه بالای ۵ میلیون")
    assert p["category"] == normalize_text("ساعت مردانه") and p["min_price"] == 5_000_000


def test_intent_words_not_in_search_text():
    p = parse("پرفروش ترین عروسک")
    assert p["sort_by"] == "most_reviewed" and p["search_text"] == "عروسک"
    p = parse("یک کیف برای استفاده‌ی روزمره می‌خوام که خیلی گرون نباشه و خریدارها هم ازش راضی باشن")
    assert p["search_text"] == "کیف روزمره" and p["min_rating"] == 80


def test_search_text_removes_price_brand_category():
    p = parse("یه کیف و کوله نایک زیر ۲ میلیون میخوام")
    assert p["category"] == normalize_text("کیف و کوله") and p["brand"] == normalize_text("نایک")
    assert p["search_text"] == "" and p["max_price"] == 2_000_000


def test_satisfaction_and_sort_intent():
    assert parse("یه کیف خوب")["min_rating"] is None
    assert parse("چند وسیله برای سفر که نظر کاربران درباره‌شون خوب باشه")["min_rating"] == 80
    assert parse("ارزان ترین کیف")["sort_by"] == "cheapest"

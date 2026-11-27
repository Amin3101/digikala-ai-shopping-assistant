from src.model import _answer_text_from_model_content


def test_parses_plain_answer_json():
    assert _answer_text_from_model_content('{"answer":"کیفیت خوب است."}') == "کیفیت خوب است."


def test_parses_fenced_json():
    content = '```json\n{"answer":"چند خریدار از کیفیت راضی بوده‌اند."}\n```'
    assert _answer_text_from_model_content(content) == "چند خریدار از کیفیت راضی بوده‌اند."


def test_parses_json_with_preamble():
    content = 'پاسخ شما:\n{"answer":"نظرها درباره کیفیت متفاوت‌اند."}'
    assert _answer_text_from_model_content(content) == "نظرها درباره کیفیت متفاوت‌اند."


def test_accepts_plain_text_instead_of_rejecting_it():
    content = "برخی خریداران از کیفیت محصول رضایت داشته‌اند."
    assert _answer_text_from_model_content(content) == content


def test_supports_legacy_claims_format_without_ids():
    content = '{"claims":[{"sentence":"کیفیت از دیدگاه برخی خریداران مناسب بوده است.","review_ids":["123"]}]}'
    assert _answer_text_from_model_content(content) == "کیفیت از دیدگاه برخی خریداران مناسب بوده است."


def test_empty_or_non_string_content_is_empty():
    assert _answer_text_from_model_content("") == ""
    assert _answer_text_from_model_content(None) == ""

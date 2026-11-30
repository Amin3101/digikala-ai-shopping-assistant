from src.model import _clean_text


def test_cleans_plain_answer():
    text = "برخی خریداران از کیفیت محصول رضایت داشته‌اند."
    assert _clean_text(text) == text


def test_removes_reasoning_tags():
    content = "<think>private reasoning</think>پاسخ نهایی"
    assert _clean_text(content) == "پاسخ نهایی"


def test_removes_markdown_fence():
    content = "```text\nپاسخ فارسی\n```"
    assert _clean_text(content) == "پاسخ فارسی"


def test_empty_or_non_string_content_is_empty():
    assert _clean_text("") == ""
    assert _clean_text(None) == ""

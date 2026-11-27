"""Deterministic Persian intent routing with an LLM-friendly fallback."""
from .text import normalize_persian


def route(query):
    text = normalize_persian(query)
    if any(word in text for word in ("مقایسه", "compare", " vs ")):
        return "compare"
    if any(word in text for word in ("پرتکرار", "مدیر", "تحلیل دسته", "برند")):
        return "analytics"
    if "دسته" in text or ("شکایت" in text and any(word in text for word in ("کل", "همه", "دسته"))):
        return "analytics"
    if any(word in text for word in (
        "چه", "ایراد", "راضی", "ارزش", "مردم", "مزیت", "قوت", "ضعف", "چطور", "چگونه"
    )):
        return "qa"
    return "search"


import re

from src import config
from src.text_processing import STOPWORDS, clean_text, normalize_text

PRICE_MULTIPLIERS = {"هزار": 1_000, "میلیون": 1_000_000, "ملیون": 1_000_000, "میلیارد": 1_000_000_000}

GENERIC_BRANDS = {normalize_text("متفرقه")}                                              

_NUM = r"(\d+(?:_\d+)?)"                                                              
_MULT = r"(هزار|میلیون|ملیون|میلیارد)?"
_L = r"(?<!\w)"                                                                               

_RANGE_PATTERNS = [
    re.compile(rf"{_L}بین\s*{_NUM}\s*{_MULT}\s*(?:تا|و)\s*{_NUM}\s*{_MULT}"),
    re.compile(rf"{_L}از\s*{_NUM}\s*{_MULT}\s*تا\s*{_NUM}\s*{_MULT}"),
]
_MAX_RE = re.compile(rf"{_L}(?:زیر|کمتر از|حداکثر|نهایتا|تا)\s*{_NUM}\s*{_MULT}")
_MIN_RE = re.compile(rf"{_L}(?:بالای|بیشتر از|حداقل|از)\s*{_NUM}\s*{_MULT}")

_SORT_RULES = [                                   
    ("cheapest", ["خیلی گرون نباشه", "گران نباشد", "گرون نباشه", "ارزان ترین", "ارزانترین", "کمترین قیمت"]),
    ("most_expensive", ["گران ترین", "گرانترین", "بیشترین قیمت"]),
    ("most_reviewed", ["پرفروش ترین", "پرفروش", "محبوب ترین", "محبوبترین", "بیشترین بازدید", "پر نظر"]),
    ("best_rated", ["بهترین", "بالاترین امتیاز", "محبوب"]),
]
_SORT_RULES = [(name, [normalize_text(p) for p in phrases]) for name, phrases in _SORT_RULES]

                                                                                               
_INTENT_PHRASES = sorted(
    {p for _, phrases in _SORT_RULES for p in phrases}
    | {normalize_text(p) for p in ["نظر کاربران", "نظر خریداران", "ارزان", "گران", "ارزون", "گرون"]},
    key=len, reverse=True,
)


def protect_numbers(text):
    text = clean_text(text)
    text = re.sub(r"(?<=\d)[,،](?=\d{3}(?!\d))", "", text)                         
    text = re.sub(r"(?<=\d)[.٫/](?=\d)", "_", text)                             
    return normalize_text(text)


def _price(number, multiplier, factor):
    value = float(number.replace("_", "."))
    if multiplier is None and value < 1000:
        return None                                                               
    return value * PRICE_MULTIPLIERS.get(multiplier, 1) * factor


def extract_price(text, price_factor=1):

    work = text
    min_price = max_price = None
    spans = []

    def blank(match):
        nonlocal work
        spans.append(match.span())
        work = work[:match.start()] + " " * (match.end() - match.start()) + work[match.end():]

    for pattern in _RANGE_PATTERNS:
        match = pattern.search(work)
        if not match:
            continue
        n1, m1, n2, m2 = match.groups()
        m1 = m1 or m2                                            
        low, high = _price(n1, m1, price_factor), _price(n2, m2, price_factor)
        if low is None or high is None:
            continue
        min_price, max_price = min(low, high), max(low, high)
        blank(match)

    if max_price is None:
        match = _MAX_RE.search(work)
        if match:
            value = _price(*match.groups(), price_factor)
            if value is not None:
                max_price = value
                blank(match)

    if min_price is None:
        match = _MIN_RE.search(work)
        if match:
            value = _price(*match.groups(), price_factor)
            if value is not None:
                min_price = value
                blank(match)

    return min_price, max_price, spans


def find_longest_match(text, candidates, min_len=2, skip=()):
    """Longest candidate that appears in `text` as whole word(s)."""
    padded = f" {text} "
    best = None
    for candidate in candidates:
        if not candidate or len(candidate) < min_len or candidate.isdigit() or candidate in skip:
            continue
        if f" {candidate} " in padded and (best is None or len(candidate) > len(best)):
            best = candidate
    return best


def _wants_satisfied_buyers(text):
    if "راضی" in text or "رضایت" in text:
        return True
    return "نظر" in text and "خوب" in text


def _drop_phrase(padded, phrase):
    return re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", padded)


def _core(text):
    return " ".join(t for t in text.split() if t not in STOPWORDS)


def parse_query(query, categories=None, brands=None, price_factor=None):
    if price_factor is None:
        price_factor = config.QUERY_TO_DATA_PRICE_FACTOR
    text = protect_numbers(query)

    min_price, max_price, spans = extract_price(text, price_factor)

    sort_by = "best_match"
    for name, phrases in _SORT_RULES:
        if any(p in text for p in phrases):
            sort_by = name
            break
    min_rating = config.SATISFIED_MIN_RATING if _wants_satisfied_buyers(text) else None

                                                               
    work = text
    for start, end in spans:
        work = work[:start] + " " * (end - start) + work[end:]
    work = f" {work.replace('_', ' ')} "
    for phrase in _INTENT_PHRASES:
        work = _drop_phrase(work, phrase)
    work = re.sub(r"\s+", " ", work).strip()

                                                                                                  
    brand = find_longest_match(work, brands or [], skip=GENERIC_BRANDS | STOPWORDS)
    if brand:
        work = re.sub(r"\s+", " ", _drop_phrase(f" {work} ", brand)).strip()

                                                                                   
                                                                                              
                                                                                  
    core = _core(work)
    category = None
    candidate = find_longest_match(work, categories or [])
    if candidate and core and core == _core(candidate):
        category = candidate

    search_text = "" if category else core

    return {
        "original_query": query,
        "search_text": search_text,
        "category": category,
        "brand": brand,
        "min_price": min_price,
        "max_price": max_price,
        "min_rating": min_rating,
        "sort_by": sort_by,
    }

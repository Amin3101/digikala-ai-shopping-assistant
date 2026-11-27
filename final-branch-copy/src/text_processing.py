
import re
import unicodedata

_DIGIT_MAP = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)
_DIACRITICS_RE = re.compile("[\u064B-\u065F\u0670\u0640]")                                      
_INVISIBLE_RE = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_PUNCT_RE = re.compile(r"[^\w\s-]")
_SPACES_RE = re.compile(r"\s+")


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and value != value:       
        return True
    return type(value).__name__ == "NAType"             


def clean_text(value):
    if _is_missing(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = text.translate(_DIGIT_MAP)
    text = _DIACRITICS_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    return _SPACES_RE.sub(" ", text).strip()


def normalize_text(value):
    text = clean_text(value).replace("\u200c", " ").lower()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACES_RE.sub(" ", text).strip()


def tokenize(text):
    return normalize_text(text).split()


                                                                       
_RAW_STOPWORDS = [
                               
    "برای", "با", "از", "به", "در", "یک", "یه", "من", "که", "و", "را", "رو", "این", "آن",
    "هم", "ی", "می", "نمی", "چند", "ازش", "ازشون", "درباره", "شون", "شان", "هاش", "اش",
                           
    "میخوام", "میخواهم", "میخوامش", "خوام", "خواهم", "بخرم", "خرید", "لطفا", "کن", "کنید",
    "کنم", "بده", "بدید", "باشه", "باشن", "باشد", "نباشه", "نباشد", "هست", "هستن", "داشته",
    "معرفی", "پیشنهاد", "استفاده",
                                                                               
    "خوب", "بهترین", "مناسب", "خیلی", "گرون", "ارزون", "نظر", "کاربران", "خریدارها",
    "خریداران", "راضی", "رضایت",
]
STOPWORDS = {normalize_text(w) for w in _RAW_STOPWORDS}

                                                                                        
                                                                                    
_RAW_SYNONYMS = {
    "گوشی": ["موبایل"],
    "موبایل": ["گوشی"],
    "لپتاپ": ["لپ تاپ"],
    "لپ تاپ": ["لپتاپ"],
    "هدفون": ["هدست"],
    "هدست": ["هدفون"],
    "هندزفری": ["ایرفون"],
    "ایرفون": ["هندزفری"],
    "کفش": ["کتانی"],
    "کتانی": ["کفش"],
    "کوله": ["کوله پشتی"],
    "سفر": ["سفری", "چمدان", "کوله"],
    "چمدان": ["ساک سفری"],
}
SYNONYMS = {
    normalize_text(k): [normalize_text(v) for v in vals]
    for k, vals in _RAW_SYNONYMS.items()
}


def expand_synonyms(text):
    tokens = tokenize(text)
    expanded = list(tokens)

    keys = list(tokens)
    keys += [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    for key in keys:
        for synonym in SYNONYMS.get(key, []):
            expanded.extend(synonym.split())

    return list(dict.fromkeys(expanded))

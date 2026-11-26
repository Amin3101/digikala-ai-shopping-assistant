"""Persian text normalization."""
import re, unicodedata

AR2FA = str.maketrans({"ي": "ی", "ك": "ک", "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴",
                      "٥": "۵", "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹"})

def normalize_persian(s):
    if s is None:
        return ""
    s = str(s)
    s = s.translate(AR2FA)
    # normalize unicode
    s = unicodedata.normalize("NFC", s)
    # remove zero-width
    s = s.replace("\u200c", " ").replace("\u200d", "")
    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    # remove diacritics
    s = re.sub(r"[\u064B-\u065F\u0670]", "", s)
    return s

def to_english_digits(s):
    if s is None: return ""
    s = str(s)
    trans = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    return s.translate(trans)

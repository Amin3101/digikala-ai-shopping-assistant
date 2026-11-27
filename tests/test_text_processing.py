from src.text_processing import clean_text, normalize_text, expand_synonyms


def test_clean_text_keeps_latin_letters_and_digits():
                                                                                 
    title = "تبلت سامسونگ مدل Galaxy Tab A7 Lite - T225 ظرفیت 32 گیگابایت"
    assert clean_text(title) == title
    assert clean_text("AC-C60") == "AC-C60"


def test_clean_text_unifies_persian_variants():
    assert clean_text("كيف ۱۲۳") == "کیف 123"
    assert clean_text("سَلام") == "سلام"


def test_normalize_text_for_matching():
    assert normalize_text("Nike  Air-Max!") == "nike air-max"
    assert normalize_text("می‌خواهم") == "می خواهم"
    assert normalize_text(None) == "" and normalize_text(float("nan")) == ""


def test_synonym_expansion_includes_bigram_keys():
    assert "لپتاپ" in expand_synonyms("لپ تاپ")
    assert set(expand_synonyms("چمدان")) >= {"چمدان", "ساک", "سفری"}

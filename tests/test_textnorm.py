from voice_assistant.textnorm import (
    char_error_rate,
    normalize_arabic,
    normalize_for_match,
    strip_diacritics,
    to_ascii_digits,
    tokenize,
    word_error_rate,
)


def test_strip_diacritics_removes_harakat():
    assert strip_diacritics("مُحَمَّد") == "محمد"


def test_normalize_unifies_alef_and_yeh():
    assert normalize_arabic("أحمد") == "احمد"
    assert normalize_arabic("إزيك") == "ازيك"
    assert normalize_arabic("مصطفى") == "مصطفي"
    assert normalize_arabic("النهاردة") == "النهارده"


def test_arabic_digits_become_ascii():
    assert to_ascii_digits("١٢٣") == "123"
    assert to_ascii_digits("۴۵") == "45"


def test_normalize_for_match_drops_punctuation():
    assert normalize_for_match("إزيك النهاردة؟") == "ازيك النهارده"
    assert normalize_for_match("  شكراً!!  ") == "شكرا"


def test_tokenize_splits_words():
    assert tokenize("أنا عايز أعرف") == ["انا", "عايز", "اعرف"]


def test_wer_perfect_match_is_zero():
    assert word_error_rate("السلام عليكم", "السلام عليكم") == 0.0


def test_wer_counts_one_wrong_word():
    assert word_error_rate("أنا عايز أعرف", "أنا عايز اعرف") == 0.0
    assert 0.2 < word_error_rate("أنا عايز أعرف الساعة", "أنا عايز اعرف") < 0.4


def test_wer_is_normalised_for_diacritics():
    assert word_error_rate("مُحَمَّد", "محمد") == 0.0


def test_cer_partial_word_error():
    assert char_error_rate("سلام", "سلام") == 0.0
    assert 0.0 < char_error_rate("سلام", "سلم") < 1.0


def test_wer_of_empty_hypothesis_is_one():
    assert word_error_rate("كلمة", "") == 1.0

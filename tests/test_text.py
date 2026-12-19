from arasr.text import normalize, ORTHOGRAPHIC, PAPER, NormConfig, config_from_dict


def test_diacritics_and_tatweel_removed():
    assert normalize("مَرْحَبًا بِكُمْ") == "مرحبا بكم"
    assert normalize("الســــلام") == "السلام"


def test_digits_to_western():
    assert normalize("٢٠٢٤ و ۱۲۳") == "2024 و 123"


def test_latin_removed_by_default_and_optional():
    assert normalize("انا بحب WhatsApp جدا") == "انا بحب جدا"
    assert "Hello" in normalize("Hello يا صاحبي", NormConfig(remove_latin=False))


def test_punctuation_removed_except_percent_at():
    assert normalize("ايه ده؟ مش عارف، والله!") == "ايه ده مش عارف والله"
    assert normalize("نسبة 50% و@ahmed") == "نسبة 50% و@"
    assert "%" in normalize("نسبة 50%") and "@" in normalize("كلمة @ كلمة")


def test_punctuation_splits_words_instead_of_joining():
    assert normalize("كلمة،كلمة") == "كلمة كلمة"


def test_orthographic_unification():
    assert normalize("أحمد إبراهيم آمن", ORTHOGRAPHIC) == "احمد ابراهيم امن"
    assert normalize("مدرسة على", ORTHOGRAPHIC) == "مدرسه علي"
    # paper mode must NOT unify
    assert normalize("أحمد", PAPER) == "أحمد"


def test_idempotent_and_whitespace():
    s = "  أَنا   رايح  المَدْرَسة،  بس مش 100% متأكد!  "
    once = normalize(s)
    assert normalize(once) == once
    assert "  " not in once


def test_none_and_empty():
    assert normalize(None) == ""
    assert normalize("   ") == ""
    assert normalize("!!!") == ""


def test_config_from_dict_ignores_unknown_keys():
    cfg = config_from_dict({"orthographic": True, "bogus": 1})
    assert cfg.orthographic is True

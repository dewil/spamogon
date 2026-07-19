from spamogon.detection.hardfilter import hard_hit


def test_hit_returns_matched_phrase():
    assert hard_hit("Лучшее казино рунета, бонус на депозит") == "казино"


def test_hit_case_insensitive():
    assert hard_hit("КАЗИНО с выводом без верификации") == "казино"


def test_no_hit_on_clean_text():
    assert hard_hit("подскажите как настроить подписку в клиенте") is None


def test_no_hit_on_empty_text():
    assert hard_hit("") is None
    assert hard_hit("   ") is None


def test_multiword_phrase_hits():
    assert hard_hit("надежные ставки на спорт, коэффициенты выше") == "ставки на спорт"


def test_earnings_scheme_hits():
    assert hard_hit("пассивный доход от 100$ в день, пиши в лс") is not None


def test_no_hit_inside_other_word():
    # substring без границ слов давал ложняк: "доход от" внутри "ледоход от"
    assert hard_hit("ледоход от Архангельска тронулся") is None
    assert hard_hit("доходчиво объяснил настройку") is None


def test_phrase_with_punctuation_still_hits():
    assert hard_hit("Казино! Бонус на первый депозит") == "казино"

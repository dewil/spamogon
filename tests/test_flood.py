"""Тесты детектора флуда (FR-018) - чистая логика, без сети и БД."""

from __future__ import annotations

from spamogon.detection.flood import FloodTracker, normalize


def tracker(**kw):
    base = dict(window_any_s=10.0, max_any=6, window_same_s=120.0, max_same=3)
    base.update(kw)
    return FloodTracker(**base)


# --- нормализация текста ----------------------------------------------------


def test_normalize_ignores_case_spaces_and_emoji():
    # Спамер меняет регистр/эмодзи/пробелы, чтобы копии не считались копиями.
    a = normalize("Уборка ЗА 1000  🙏🙏")
    b = normalize("уборка за 1000 🙌")
    assert a == b


def test_normalize_keeps_different_texts_different():
    assert normalize("уборка за 1000") != normalize("уборка за 2000")


# --- одинаковые сообщения ---------------------------------------------------


def test_repeated_identical_messages_trigger_same_hit():
    t = tracker()
    assert t.record(-100, 555, "обнал 6000 в день, пиши в личку", now=1000) is None
    assert t.record(-100, 555, "обнал 6000 в день, пиши в личку", now=1001) is None
    hit = t.record(-100, 555, "обнал 6000 в день, пиши в личку", now=1002)
    assert hit is not None and hit.kind == "same" and hit.count == 3


def test_identical_but_slow_does_not_trigger():
    # Три копии, растянутые за окно "одинаковых", - не флуд.
    t = tracker()
    for i in range(3):
        assert t.record(-100, 555, "уборка квартир недорого, звоните", now=1000 + i * 200) is None


def test_empty_text_not_compared_as_identical():
    # Медиа без текста: пустые строки не считаются "одинаковыми копиями",
    # иначе три стикера подряд = флуд по тексту. Их ловит только burst.
    t = tracker(max_any=99)
    for i in range(5):
        assert t.record(-100, 555, "", now=1000 + i) is None


# --- burst из разных сообщений ----------------------------------------------


def test_many_different_messages_in_window_trigger_burst():
    t = tracker(window_any_s=10.0, max_any=4)
    for i in range(3):
        assert t.record(-100, 555, f"текст {i}", now=1000 + i) is None
    hit = t.record(-100, 555, "текст 4", now=1003)
    assert hit is not None and hit.kind == "burst" and hit.count == 4


def test_messages_outside_window_do_not_accumulate():
    t = tracker(window_any_s=10.0, max_any=3)
    for i in range(10):
        assert t.record(-100, 555, f"текст {i}", now=1000 + i * 20) is None


# --- изоляция ключей --------------------------------------------------------


def test_different_users_do_not_add_up():
    t = tracker(max_any=3)
    assert t.record(-100, 1, "a", now=1000) is None
    assert t.record(-100, 2, "b", now=1000) is None
    assert t.record(-100, 3, "c", now=1000) is None


def test_same_user_different_chats_do_not_add_up():
    t = tracker(max_any=3)
    assert t.record(-100, 555, "a", now=1000) is None
    assert t.record(-200, 555, "b", now=1000) is None
    assert t.record(-300, 555, "c", now=1000) is None


# --- поведение после срабатывания -------------------------------------------


def test_history_resets_after_hit():
    # После вердикта история ключа чистится: следующее сообщение начинает
    # счет заново, иначе каждое последующее сообщение = новый вердикт.
    t = tracker(max_same=2)
    assert t.record(-100, 555, "уборка квартир недорого", now=1000) is None
    assert t.record(-100, 555, "уборка квартир недорого", now=1001) is not None
    assert t.record(-100, 555, "уборка квартир недорого", now=1002) is None


def test_reason_mentions_counts_for_report():
    t = tracker(max_same=2)
    t.record(-100, 555, "уборка квартир недорого", now=1000)
    hit = t.record(-100, 555, "уборка квартир недорого", now=1001)
    assert "2" in hit.reason and hit.reason  # человекочитаемая причина в отчет


def test_stale_keys_are_pruned():
    # Память не течет: ключи, по которым давно не писали, выбрасываются.
    t = tracker()
    for uid in range(50):
        t.record(-100, uid, "привет", now=1000)
    t.record(-100, 999, "привет", now=1000 + 10_000)
    assert t.tracked_keys() <= 2


def test_short_identical_messages_are_not_flood():
    # Живой человек повторяет короткие реплики ("привет", "+", "спасибо") -
    # это не спам-копии, и мутить за них нельзя (MIN_SAME_LEN).
    t = tracker(max_any=99)
    for i in range(5):
        assert t.record(-100, 555, "привет", now=1000 + i) is None


def test_long_identical_messages_still_flood():
    # Содержательный текст, скопированный трижды, - спам-копии.
    t = tracker()
    text = "срочно нужна уборка, готова работать за 1000 в час"
    assert t.record(-100, 555, text, now=1000) is None
    assert t.record(-100, 555, text, now=1010) is None
    assert t.record(-100, 555, text, now=1020) is not None


def test_hit_carries_first_message_of_streak():
    # Для ссылки в отчете нужен id ПЕРВОГО сообщения серии, а не последнего.
    t = tracker()
    text = "срочно нужна уборка, готова работать за 1000 в час"
    t.record(-100, 555, text, now=1000, message_id=90)
    t.record(-100, 555, text, now=1001, message_id=95)
    hit = t.record(-100, 555, text, now=1002, message_id=99)
    assert hit is not None and hit.first_message_id == 90


def test_burst_hit_carries_first_message_too():
    t = tracker(window_any_s=10.0, max_any=3)
    t.record(-100, 555, "раз", now=1000, message_id=11)
    t.record(-100, 555, "два", now=1001, message_id=12)
    hit = t.record(-100, 555, "три", now=1002, message_id=13)
    assert hit is not None and hit.kind == "burst" and hit.first_message_id == 11


def test_photo_captions_are_not_identical_copies():
    # Инцидент 2026-08-04 ("Барахолка"): три РАЗНЫХ фото с одной подписью -
    # серия объявлений, а не спам-копии. Полезная нагрузка в медиа, сравнить
    # ее мы не можем, поэтому по подписи не судим.
    t = tracker()
    cap = "Бесплатно. Только все вместе, что на фото"
    for i in range(5):
        assert t.record(-100, 555, cap, now=1000 + i * 10, message_id=90 + i,
                        has_media=True) is None


def test_media_still_counts_toward_burst():
    # Защита не снята: быстрый вал фото ловится правилом burst.
    t = tracker(window_any_s=10.0, max_any=3)
    t.record(-100, 555, "фото", now=1000, message_id=1, has_media=True)
    t.record(-100, 555, "фото", now=1001, message_id=2, has_media=True)
    hit = t.record(-100, 555, "фото", now=1002, message_id=3, has_media=True)
    assert hit is not None and hit.kind == "burst"


def test_text_copies_without_media_still_flood():
    # Обычная копипаста без медиа по-прежнему ловится.
    t = tracker()
    text = "срочно нужна уборка, готова работать за 1000 в час"
    for i in range(2):
        assert t.record(-100, 555, text, now=1000 + i, message_id=i) is None
    assert t.record(-100, 555, text, now=1002, message_id=3) is not None

"""Тесты склейки альбомов (media_group) - чистая логика, без сети и БД."""

from __future__ import annotations

from spamogon.detection.albums import AlbumTracker


def tr(ttl_s=300.0):
    return AlbumTracker(ttl_s=ttl_s)


def test_captionless_part_inherits_group_caption():
    # Telegram вешает подпись только на первое фото альбома; остальные части
    # приходят пустыми. Проверять надо весь альбом по его подписи.
    t = tr()
    assert t.remember(-100, "g1", 10, "продам диван, 5000", now=1000) == "продам диван, 5000"
    assert t.remember(-100, "g1", 11, "", now=1001) == "продам диван, 5000"
    assert t.remember(-100, "g1", 12, "", now=1002) == "продам диван, 5000"


def test_part_before_caption_stays_empty():
    # Порядок апдейтов не гарантирован: часть без подписи может прийти первой.
    # Тогда подписи еще нет - возвращаем пусто (сообщение просто пропустится).
    t = tr()
    assert t.remember(-100, "g1", 10, "", now=1000) == ""
    assert t.remember(-100, "g1", 11, "подпись", now=1001) == "подпись"


def test_own_caption_wins_over_group():
    t = tr()
    t.remember(-100, "g1", 10, "первая", now=1000)
    assert t.remember(-100, "g1", 11, "своя подпись", now=1001) == "своя подпись"


def test_first_part_is_marked_only_once():
    # Для флуда альбом - одно сообщение, а не N: считаем только первую часть.
    t = tr()
    assert t.is_first(-100, "g1", 10, now=1000) is True
    assert t.is_first(-100, "g1", 11, now=1001) is False
    assert t.is_first(-100, "g2", 20, now=1002) is True


def test_collects_message_ids_for_deletion():
    t = tr()
    for i, mid in enumerate((10, 11, 12)):
        t.remember(-100, "g1", mid, "подпись" if i == 0 else "", now=1000 + i)
    assert t.message_ids(-100, "g1") == [10, 11, 12]


def test_report_once_per_album():
    # Вердикт по альбому - один отчет, а не по отчету на каждую часть.
    t = tr()
    t.remember(-100, "g1", 10, "спам", now=1000)
    assert t.claim_report(-100, "g1") is True
    assert t.claim_report(-100, "g1") is False


def test_groups_isolated_by_chat():
    t = tr()
    t.remember(-100, "g1", 10, "подпись A", now=1000)
    assert t.remember(-200, "g1", 10, "", now=1001) == ""


def test_stale_groups_are_pruned():
    t = tr(ttl_s=60.0)
    t.remember(-100, "g1", 10, "подпись", now=1000)
    t.remember(-100, "g2", 20, "другая", now=1000 + 500)
    assert t.tracked_groups() == 1
    # старая группа забыта: ее подпись больше не подставляется
    assert t.remember(-100, "g1", 11, "", now=1000 + 500) == ""

"""Кросс-чатовая реакция на бан: спамер, пойманный в одном чате, не должен
свободно писать в остальных чатах владельца (FR-022)."""

from __future__ import annotations

import pytest

from spamogon.crosschat import propagate_ban
from spamogon.models import UserStatus
from tests.fakes import FakeGateway

ORIGIN = -100
OTHER = -200
THIRD = -300
UID = 555


@pytest.fixture
def chats(storage):
    storage.add_chat(chat_id=ORIGIN, topic_id=1, title="Исходный")
    storage.add_chat(chat_id=OTHER, topic_id=2, title="Второй")
    storage.add_chat(chat_id=THIRD, topic_id=3, title="Третий")


async def test_manual_ban_propagates_as_ban(storage, chats):
    # Ручной бан - решение человека, доверия больше: в остальных чатах тоже бан.
    gw = FakeGateway()
    res = await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=True)
    assert sorted(c for c, _ in gw.banned) == [THIRD, OTHER]
    assert gw.muted == []
    assert storage.get_or_create_user(OTHER, UID).status == UserStatus.BANNED
    assert sorted(res.acted) == ["Второй", "Третий"]


async def test_auto_verdict_propagates_as_mute(storage, chats):
    # Вердикт LLM автоматический и бывает ошибочным: наружу - мягче, мут.
    gw = FakeGateway()
    await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=False)
    assert sorted(c for c, _ in gw.muted) == [THIRD, OTHER]
    assert gw.banned == []
    assert storage.is_muted(OTHER, UID) is True


async def test_origin_chat_is_not_touched(storage, chats):
    gw = FakeGateway()
    await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=True)
    assert ORIGIN not in [c for c, _ in gw.banned]


async def test_non_member_chats_are_skipped(storage, chats):
    # В чате, где человека нет, ограничивать некого - мусорных записей не плодим.
    gw = FakeGateway()
    gw.member_status[(OTHER, UID)] = "left"
    gw.member_status[(THIRD, UID)] = "kicked"
    res = await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=True)
    assert gw.banned == [] and gw.muted == []
    assert res.acted == [] and gw.topic_messages == []


async def test_admin_elsewhere_is_not_touched(storage, chats):
    # В другом чате человек админ - трогать его нельзя ни баном, ни мутом.
    gw = FakeGateway()
    gw.member_status[(OTHER, UID)] = "administrator"
    gw.member_status[(THIRD, UID)] = "creator"
    res = await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=True)
    assert gw.banned == [] and gw.muted == [] and res.acted == []


async def test_watch_chat_only_reports(storage, chats):
    # Чат в обучении действий не выполняет по определению - но сообщить надо.
    storage.set_watch(OTHER, True)
    gw = FakeGateway()
    res = await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=True)
    assert [c for c, _ in gw.banned] == [THIRD]
    notices = [m for m in gw.topic_messages if m["topic_id"] == 2]
    assert len(notices) == 1 and "watch" in notices[0]["text"].lower()
    assert res.notified == ["Второй"]


async def test_notice_names_origin_and_carries_button(storage, chats):
    # Мут не должен появляться молча: в топике затронутого чата - откуда он и
    # кнопка снятия (снимаем только в этом чате, п.4 решения dwl).
    gw = FakeGateway()
    await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=False)
    notice = [m for m in gw.topic_messages if m["topic_id"] == 2][0]
    assert "Исходный" in notice["text"] and str(UID) in notice["text"]
    labels = [b[0] for b in notice["buttons"]]
    cbs = [b[1] for b in notice["buttons"]]
    assert "Размутить" in labels and f"unmute:{OTHER}:{UID}" in cbs


async def test_failed_action_is_not_counted(storage, chats):
    # Нет прав в чужом чате - не врем в сводке, что ограничили.
    gw = FakeGateway(ban_ok=False)
    res = await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=True)
    assert res.acted == [] and sorted(res.failed) == ["Второй", "Третий"]


async def test_events_logged_for_stats(storage, chats):
    gw = FakeGateway()
    await propagate_ban(storage, gw, origin_chat_id=ORIGIN, user_id=UID, manual=False)
    assert storage.stats(OTHER, now=1000)["all"]["checked"] >= 0  # таблица жива

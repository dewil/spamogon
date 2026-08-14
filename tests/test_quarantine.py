"""Карантин с апелляцией (FR-024): кнопка "Это не спам" вместо мгновенного бана.

Идея dwl: при подозрении бот не рубит сразу, а даёт чату короткое окно, чтобы
живой участник вступился. Никто не вступился - сообщение удаляется.
"""

from __future__ import annotations

import pytest

from spamogon.models import UserStatus
from spamogon.quarantine import QUARANTINE_WINDOW_S, start_quarantine, sweep_expired, vouch
from tests.fakes import FakeGateway

CHAT = -100
AUTHOR = 555
VOUCHER = 777
MID = 42


@pytest.fixture
def chat(storage):
    storage.add_chat(chat_id=CHAT, topic_id=7, title="Чат")
    storage.set_action(CHAT, "quarantine")


def clock(t=1000.0):
    return lambda: t


async def test_suspicious_message_gets_appeal_button(storage, chat):
    gw = FakeGateway()
    ok = await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    assert ok is True
    sent = gw.chat_messages[-1]
    assert sent["chat_id"] == CHAT
    assert [b[0] for b in sent["buttons"]] == ["Это не спам"]
    # само сообщение пока НЕ удалено - в этом и смысл окна
    assert gw.deleted == []
    assert storage.has_pending_quarantine(CHAT, MID) is True


async def test_vouch_keeps_message_and_counts_it_clean(storage, chat):
    gw = FakeGateway()
    await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    bot_mid = gw.chat_messages[-1]["message_id"]
    ok = await vouch(storage, gw, CHAT, MID, voucher_id=VOUCHER)
    assert ok is True
    # сообщение автора осталось, убрана только реплика бота
    assert (CHAT, bot_mid) in gw.deleted and (CHAT, MID) not in gw.deleted
    assert storage.has_pending_quarantine(CHAT, MID) is False
    assert storage.get_or_create_user(CHAT, AUTHOR).msg_count == 1


async def test_author_cannot_vouch_for_himself(storage, chat):
    # Иначе спамер спасает свой же спам одним нажатием.
    gw = FakeGateway()
    await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    assert await vouch(storage, gw, CHAT, MID, voucher_id=AUTHOR) is False
    assert storage.has_pending_quarantine(CHAT, MID) is True


async def test_timeout_deletes_both_messages(storage, chat):
    # Никто не вступился - удаляем и подозрительное сообщение, и реплику бота.
    gw = FakeGateway()
    await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    bot_mid = gw.chat_messages[-1]["message_id"]
    n = await sweep_expired(storage, gw, now=1000.0 + QUARANTINE_WINDOW_S + 1)
    assert n == 1
    assert (CHAT, MID) in gw.deleted and (CHAT, bot_mid) in gw.deleted
    assert storage.has_pending_quarantine(CHAT, MID) is False


async def test_timeout_does_not_ban_author(storage, chat):
    # Карантин - мягкий режим: удаляем сообщение, но человека не выкидываем.
    gw = FakeGateway()
    await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    await sweep_expired(storage, gw, now=1000.0 + QUARANTINE_WINDOW_S + 1)
    assert gw.banned == [] and gw.muted == []
    assert storage.get_or_create_user(CHAT, AUTHOR).status != UserStatus.BANNED


async def test_sweep_ignores_fresh_quarantine(storage, chat):
    gw = FakeGateway()
    await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    assert await sweep_expired(storage, gw, now=1000.0 + 3) == 0
    assert gw.deleted == []


async def test_outcome_reported_to_admin_topic(storage, chat):
    gw = FakeGateway()
    await start_quarantine(storage, gw, CHAT, AUTHOR, MID, "реклама", clock=clock())
    await sweep_expired(storage, gw, now=1000.0 + QUARANTINE_WINDOW_S + 1)
    texts = " ".join(m["text"] for m in gw.topic_messages)
    assert "карантин" in texts.lower() and str(AUTHOR) in texts


async def test_vouch_without_pending_is_noop(storage, chat):
    gw = FakeGateway()
    assert await vouch(storage, gw, CHAT, MID, voucher_id=VOUCHER) is False

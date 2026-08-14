"""Капча на входе (FR-023): одна кнопка, не нажал - кик с правом вернуться."""

from __future__ import annotations

import pytest

from spamogon.captcha import CAPTCHA_TIMEOUT_S, challenge, pass_captcha, sweep_expired
from spamogon.models import UserStatus
from tests.fakes import FakeGateway

CHAT = -100
UID = 555


@pytest.fixture
def chat(storage):
    storage.add_chat(chat_id=CHAT, topic_id=7, title="Чат")
    storage.set_captcha(CHAT, True)


def clock(t=1000.0):
    return lambda: t


async def test_new_member_is_muted_and_challenged(storage, chat):
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    assert (CHAT, UID) in gw.muted                      # писать пока нельзя
    sent = gw.chat_messages[-1]                          # сообщение в самом чате
    assert sent["chat_id"] == CHAT and "Вася" in sent["text"]
    assert [b[0] for b in sent["buttons"]] == ["Подтвердить"]
    assert storage.has_pending_captcha(CHAT, UID) is True


async def test_captcha_off_does_nothing(storage):
    storage.add_chat(chat_id=CHAT, topic_id=7, title="Чат")  # флаг по умолчанию выкл
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    assert gw.muted == [] and gw.chat_messages == []
    assert storage.has_pending_captcha(CHAT, UID) is False


async def test_watch_chat_does_not_challenge(storage, chat):
    # В обучении бот действий не выполняет - мутить новичков тем более.
    storage.set_watch(CHAT, True)
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    assert gw.muted == [] and storage.has_pending_captcha(CHAT, UID) is False


async def test_pressing_button_unmutes_and_cleans_up(storage, chat):
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    mid = gw.chat_messages[-1]["message_id"]
    ok = await pass_captcha(storage, gw, CHAT, UID)
    assert ok is True
    assert (CHAT, UID) in gw.unmuted
    assert (CHAT, mid) in gw.deleted                     # сообщение капчи убрано
    assert storage.has_pending_captcha(CHAT, UID) is False


async def test_pressing_without_pending_is_noop(storage, chat):
    # Чужое нажатие или повторный тап по старой кнопке ничего не делает.
    gw = FakeGateway()
    assert await pass_captcha(storage, gw, CHAT, UID) is False
    assert gw.unmuted == []


async def test_timeout_kicks_with_right_to_return(storage, chat):
    # Кик = бан + немедленный разбан: человек может зайти заново по ссылке.
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    mid = gw.chat_messages[-1]["message_id"]
    kicked = await sweep_expired(storage, gw, now=1000.0 + CAPTCHA_TIMEOUT_S + 1)
    assert kicked == 1
    assert (CHAT, UID) in gw.banned and (CHAT, UID) in gw.unbanned
    assert (CHAT, mid) in gw.deleted
    assert storage.has_pending_captcha(CHAT, UID) is False
    # кик - не бан: статус в базе не должен стать banned
    assert storage.get_or_create_user(CHAT, UID).status != UserStatus.BANNED


async def test_sweep_ignores_fresh_captchas(storage, chat):
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    assert await sweep_expired(storage, gw, now=1000.0 + 10) == 0
    assert gw.banned == []


async def test_pending_captcha_reported_to_admin_topic_on_kick(storage, chat):
    gw = FakeGateway()
    await challenge(storage, gw, CHAT, UID, "Вася", clock=clock())
    await sweep_expired(storage, gw, now=1000.0 + CAPTCHA_TIMEOUT_S + 1)
    texts = " ".join(m["text"] for m in gw.topic_messages)
    assert str(UID) in texts and "капч" in texts.lower()

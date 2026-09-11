"""Тесты боевого AiogramGateway: обработка flood (429) и ошибок прав.

Bot подменяется лёгким дублем, sleep инъектируется (no-op) - сети и задержек
в тестах нет.
"""

from __future__ import annotations

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter

from spamogon.gateway import BanOutcome
from spamogon.handlers.telegram_gateway import AiogramGateway


def _flood(retry_after=1):
    return TelegramRetryAfter(method=object(), message="flood", retry_after=retry_after)


def _forbidden():
    return TelegramForbiddenError(method=object(), message="not enough rights")


class FakeBot:
    def __init__(self, ban_effects=None):
        self.ban_effects = list(ban_effects or [])
        self.ban_calls = 0

    async def ban_chat_member(self, chat_id, user_id):
        self.ban_calls += 1
        if self.ban_effects:
            eff = self.ban_effects.pop(0)
            if isinstance(eff, Exception):
                raise eff
        return True


def _gw(bot, slept):
    async def fake_sleep(seconds):
        slept.append(seconds)

    return AiogramGateway(bot, -500, sleep=fake_sleep, flood_retries=2)


async def test_ban_retries_on_flood_then_succeeds():
    # B4: 429 flood - это не потеря прав; ждём retry_after и повторяем.
    bot = FakeBot(ban_effects=[_flood(3)])  # первый вызов - flood, второй - успех
    slept = []
    ok = await _gw(bot, slept).ban_member(-100, 555)
    assert ok == BanOutcome.OK
    assert bot.ban_calls == 2
    assert slept == [3]


async def test_ban_flood_exhausted_returns_false():
    # Постоянный flood: после исчерпания ретраев - False (не зациклиться).
    bot = FakeBot(ban_effects=[_flood(1), _flood(1), _flood(1)])
    slept = []
    ok = await _gw(bot, slept).ban_member(-100, 555)
    assert ok == BanOutcome.FLOOD  # исчерпанный flood != потеря прав (B4)
    assert bot.ban_calls == 3  # первичная + 2 ретрая


async def test_ban_permission_error_returns_false_without_retry():
    # Потеря прав (Forbidden) - сразу False, без ретраев и без сна.
    bot = FakeBot(ban_effects=[_forbidden()])
    slept = []
    ok = await _gw(bot, slept).ban_member(-100, 555)
    assert ok == BanOutcome.FORBIDDEN
    assert bot.ban_calls == 1
    assert slept == []


class SendBot:
    """Bot, у которого send_message падает (удалённый топик/длинный текст)."""

    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

    async def send_message(self, **kwargs):
        self.calls += 1
        raise self.exc


async def test_send_topic_message_swallows_send_error():
    # C3: ошибка отправки в топик (удалён/лимит) не должна ронять хендлер.
    bot = SendBot(TelegramBadRequest(method=object(), message="message thread not found"))
    gw = AiogramGateway(bot, -500, sleep=_noop_sleep, flood_retries=0)
    # не бросает наружу; возвращает управление
    await gw.send_topic_message(7, "текст")
    assert bot.calls == 1


async def _noop_sleep(_):
    pass


# --- US-001: проверка прав бота в защищаемом чате ---------------------------


class _RightsBot:
    """Дубль Bot: отдает членство самого бота в чате."""

    def __init__(self, member=None, raises=None):
        self.member = member
        self.raises = raises
        self.asked: list[tuple[int, int]] = []

    async def get_me(self):
        return type("Me", (), {"id": 42})()

    async def get_chat_member(self, chat_id, user_id):
        self.asked.append((chat_id, user_id))
        if self.raises is not None:
            raise self.raises
        return self.member


def _member(status, **rights):
    return type("Member", (), {"status": status, **rights})()


async def test_missing_rights_empty_when_bot_is_admin_with_rights():
    bot = _RightsBot(_member("administrator", can_delete_messages=True, can_restrict_members=True))
    gw = AiogramGateway(bot, admin_chat_id=-1, sleep=_noop_sleep)
    assert await gw.missing_bot_rights(-100) == []
    assert bot.asked == [(-100, 42)]  # спрашиваем именно про себя


async def test_missing_rights_reports_not_admin():
    bot = _RightsBot(_member("member"))
    gw = AiogramGateway(bot, admin_chat_id=-1, sleep=_noop_sleep)
    assert await gw.missing_bot_rights(-100) == ["права администратора"]


async def test_missing_rights_lists_each_missing_permission():
    bot = _RightsBot(_member("administrator", can_delete_messages=False, can_restrict_members=False))
    gw = AiogramGateway(bot, admin_chat_id=-1, sleep=_noop_sleep)
    assert await gw.missing_bot_rights(-100) == ["удаление сообщений", "бан участников"]


async def test_missing_rights_none_when_api_fails():
    # Отличать "прав нет" от "не удалось спросить": во втором случае решение
    # принимает вызывающий, а не мы за него.
    bot = _RightsBot(raises=_forbidden())
    gw = AiogramGateway(bot, admin_chat_id=-1, sleep=_noop_sleep)
    assert await gw.missing_bot_rights(-100) is None

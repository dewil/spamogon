"""Тесты нормализации апдейтов и сборки диспетчера (переходник aiogram).

Сеть не трогаем: aiogram Bot конструируется с фиктивным (валидным по формату)
токеном, апдейты подменяются лёгкими дублями. Проверяем чистую логику
переходника (to_incoming, _resolve_target) и что build_dispatcher собирается.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from aiogram import Bot, Dispatcher

from spamogon.admin import Admin
from spamogon.config import Config
from spamogon.handlers.bot import (
    _is_user_forward,
    _manual_delete_source,
    _resolve_source_message_id,
    _resolve_target,
    build_dispatcher,
    to_incoming,
)
from spamogon.participant import ReportHandler
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway, cas_result, ham

CFG = Config(
    bot_token="t",
    admin_chat_id=-500,
    owner_id=1,
    llm_base_url="http://llm",
    llm_model="m",
    llm_token="k",
)

FAKE_TOKEN = "123456:AAHfake-token_ForTests1234567890"



def _user(uid, name="Вася", username="vasya", is_bot=False):
    return SimpleNamespace(id=uid, full_name=name, username=username, is_bot=is_bot)


def _msg(**kw):
    base = dict(
        chat=SimpleNamespace(id=-100, type="supergroup", title="Чат"),
        from_user=_user(555),
        message_id=9,
        text="привет",
        caption=None,
        new_chat_members=None,
        left_chat_member=None,
        pinned_message=None,
        new_chat_title=None,
        new_chat_photo=None,
        group_chat_created=None,
        forum_topic_created=None,
        forward_origin=None,
        forward_from=None,
        reply_to_message=None,
    )
    for attr in ("photo", "video", "document", "animation", "sticker", "voice", "audio", "video_note"):
        base[attr] = None
    base.update(kw)
    return SimpleNamespace(**base)


def test_to_incoming_basic_fields():
    inc = to_incoming(_msg(text="купи казино"))
    assert inc.chat_id == -100
    assert inc.user_id == 555
    assert inc.message_id == 9
    assert inc.text == "купи казино"
    assert inc.author_name == "Вася"
    assert inc.author_username == "vasya"


def test_to_incoming_service_message_detected():
    inc = to_incoming(_msg(text="", new_chat_members=[_user(999)]))
    assert inc.is_service is True


def test_to_incoming_channel_forward_and_media():
    origin = SimpleNamespace(type="channel", chat=SimpleNamespace(id=-1))
    inc = to_incoming(_msg(text="", caption=None, forward_origin=origin, photo=[object()]))
    assert inc.is_forward_from_channel is True
    assert inc.has_media is True


def test_resolve_target_from_numeric_arg():
    command = SimpleNamespace(args="555")
    assert _resolve_target(_msg(), command) == 555


def test_resolve_target_from_reply_forward():
    origin = SimpleNamespace(sender_user=_user(777))
    reply = _msg(from_user=_user(777), forward_origin=origin)
    assert _resolve_target(_msg(reply_to_message=reply), None) == 777


def test_resolve_target_none_when_unresolvable():
    assert _resolve_target(_msg(), SimpleNamespace(args="@vasya")) is None
    assert _resolve_target(_msg(), None) is None


def test_resolve_target_username_documented_not_in_mvp():
    # C6 (перенос в этап 2): @username не резолвится в user_id (Bot API не даёт
    # надёжного resolveUsername для юзеров). Ожидаем честный None, а не догадку.
    assert _resolve_target(_msg(), SimpleNamespace(args="@spammer")) is None
    assert _resolve_target(_msg(), SimpleNamespace(args="@another_user extra")) is None


def test_resolve_target_plain_reply_uses_author():
    # Обычный reply (не форвард) на сообщение автора в чате -> его id.
    reply = _msg(from_user=_user(321), forward_origin=None, forward_from=None)
    assert _resolve_target(_msg(reply_to_message=reply), None) == 321


def test_resolve_target_hidden_forward_returns_none_not_forwarder():
    # C1: скрытый оригинальный отправитель (privacy) -> None, а не форвардер.
    origin = SimpleNamespace(type="hidden_user")  # нет sender_user
    reply = _msg(from_user=_user(999), forward_origin=origin, forward_from=None)
    assert _resolve_target(_msg(reply_to_message=reply), None) is None


def test_resolve_target_channel_forward_returns_none():
    # C1: форвард из канала - нет пользователя-отправителя -> None.
    origin = SimpleNamespace(type="channel", chat=SimpleNamespace(id=-1))
    reply = _msg(from_user=_user(999), forward_origin=origin, forward_from=None)
    assert _resolve_target(_msg(reply_to_message=reply), None) is None


def test_source_message_id_from_matching_channel_forward():
    # C5: id исходного сообщения берём только из channel-форварда того же чата.
    origin = SimpleNamespace(chat=SimpleNamespace(id=-100), message_id=42)
    reply = _msg(forward_origin=origin)
    assert _resolve_source_message_id(reply, target_chat_id=-100) == 42


def test_source_message_id_none_for_user_forward():
    # Форвард от пользователя не несёт id исходного сообщения -> None (не удаляем
    # наугад: message_id уникален внутри чата, можно снести чужое).
    origin = SimpleNamespace(sender_user=_user(777))  # нет message_id/chat
    reply = _msg(forward_origin=origin)
    assert _resolve_source_message_id(reply, target_chat_id=-100) is None


def test_source_message_id_none_for_foreign_chat_forward():
    # Форвард из ДРУГОГО чата/канала -> None (id из чужого чата удалять нельзя).
    origin = SimpleNamespace(chat=SimpleNamespace(id=-555), message_id=42)
    reply = _msg(forward_origin=origin)
    assert _resolve_source_message_id(reply, target_chat_id=-100) is None


def test_source_message_id_none_without_reply():
    assert _resolve_source_message_id(None, target_chat_id=-100) is None


def test_manual_delete_source_hints_on_user_forward():
    # C5: /ban по форварду ОТ ПОЛЬЗОВАТЕЛЯ - цель есть, но id исходного сообщения
    # недоступен. Вместо молчаливого недо-бана возвращаем подсказку админу.
    origin = SimpleNamespace(sender_user=_user(777))  # форвард пользователя
    reply = _msg(from_user=_user(777), forward_origin=origin, forward_from=None)
    source_mid, hint = _manual_delete_source(reply, target=777, target_chat_id=-100)
    assert source_mid is None
    assert hint is not None
    assert "777" in hint and "вручную" in hint.lower()


def test_manual_delete_source_hint_does_not_assert_ban():
    # C5: подсказка формируется ДО вызова ban_member и бан может провалиться
    # (flood/forbidden -> admin шлёт своё «не удалось забанить»). Подсказка не
    # должна утверждать факт бана - иначе при неуспешном бане админ видит ложное
    # «id=... забанен».
    origin = SimpleNamespace(sender_user=_user(777))
    reply = _msg(from_user=_user(777), forward_origin=origin, forward_from=None)
    _, hint = _manual_delete_source(reply, target=777, target_chat_id=-100)
    assert hint is not None
    assert "забанен" not in hint.lower()


def test_manual_delete_source_forward_from_user_also_hints():
    # Вариант форварда через forward_from (не через forward_origin).
    reply = _msg(forward_origin=None, forward_from=_user(888))
    source_mid, hint = _manual_delete_source(reply, target=888, target_chat_id=-100)
    assert source_mid is None and hint is not None and "888" in hint


def test_manual_delete_source_channel_forward_deletes_no_hint():
    # Channel-форвард того же чата: id известен, удаляем без подсказки.
    origin = SimpleNamespace(chat=SimpleNamespace(id=-100), message_id=42)
    reply = _msg(forward_origin=origin)
    source_mid, hint = _manual_delete_source(reply, target=None, target_chat_id=-100)
    assert source_mid == 42 and hint is None


def test_manual_delete_source_numeric_ban_no_hint():
    # /ban <user_id> без reply - легитимно нет сообщения для удаления, без подсказки.
    source_mid, hint = _manual_delete_source(None, target=555, target_chat_id=-100)
    assert source_mid is None and hint is None


def test_is_user_forward_variants():
    assert _is_user_forward(None) is False
    # channel-форвард - не пользовательский
    ch = _msg(forward_origin=SimpleNamespace(type="channel", chat=SimpleNamespace(id=-1)))
    assert _is_user_forward(ch) is False
    # скрытый пользователь (privacy) - нет sender_user
    hidden = _msg(forward_origin=SimpleNamespace(type="hidden_user"))
    assert _is_user_forward(hidden) is False


@pytest.fixture
def bot():
    b = Bot(token=FAKE_TOKEN)
    yield b


def test_build_dispatcher_assembles(storage, bot):
    gw = FakeGateway()
    pipeline = Pipeline(
        storage=storage, gateway=gw, config=CFG, banlist_check=cas_result(False), llm_classify=ham()
    )
    admin = Admin(storage, gw, CFG)
    reporter = ReportHandler(storage=storage, gateway=gw)
    dp = build_dispatcher(
        bot=bot,
        storage=storage,
        gateway=gw,
        config=CFG,
        pipeline=pipeline,
        admin=admin,
        reporter=reporter,
    )
    assert isinstance(dp, Dispatcher)
    assert len(dp.sub_routers) == 2


async def test_ban_in_topic_applies_to_linked_chat_via_real_router(storage):
    """US-008: команда, отправленная в топик, действует на привязанный чат.

    Прогон через настоящий Dispatcher: маршрут "топик -> chat_id" живет в
    хендлере, и подмена его прямым вызовом Admin эту связь не проверяет.
    """
    import datetime

    from aiogram.types import Chat, Message, MessageOriginUser, Update
    from aiogram.types import User as TgUser

    storage.add_chat(chat_id=-100, topic_id=77, title="Чат")
    gw = FakeGateway()
    bot = Bot(FAKE_TOKEN)
    admin = Admin(storage, gw, CFG)
    pipeline = Pipeline(storage=storage, gateway=gw, config=CFG,
                        banlist_check=cas_result(False), llm_classify=ham())
    reporter = ReportHandler(storage=storage, gateway=gw)
    dp = build_dispatcher(bot=bot, storage=storage, gateway=gw, config=CFG,
                          pipeline=pipeline, admin=admin, reporter=reporter)

    now = datetime.datetime.now(datetime.timezone.utc)
    spammer = TgUser(id=777, is_bot=False, first_name="Спамер")
    reply = Message(
        message_id=41, date=now, chat=Chat(id=CFG.admin_chat_id, type="supergroup"),
        from_user=TgUser(id=1, is_bot=False, first_name="dwl"), text="форвард спама",
        forward_origin=MessageOriginUser(type="user", date=now, sender_user=spammer),
    )
    command = Message(
        message_id=42, date=now, chat=Chat(id=CFG.admin_chat_id, type="supergroup"),
        from_user=TgUser(id=1, is_bot=False, first_name="dwl"),
        message_thread_id=77, text="/ban", reply_to_message=reply,
    )

    await dp.feed_update(bot, Update(update_id=1, message=command))
    await bot.session.close()

    assert gw.banned == [(-100, 777)]  # чат взят из привязки топика, цель - из форварда


async def test_spam_on_user_forward_bans_author_and_warns_about_manual_delete(storage):
    """US-008: /spam ответом на форвард от пользователя банит автора оригинала.

    id исходного сообщения Telegram в таком форварде не отдает, поэтому бот
    предупреждает, что удалять надо руками, - и все равно банит.
    """
    import datetime

    from aiogram.types import Chat, Message, MessageOriginUser, Update
    from aiogram.types import User as TgUser

    storage.add_chat(chat_id=-100, topic_id=77, title="Чат")
    gw = FakeGateway()
    bot = Bot(FAKE_TOKEN)
    admin = Admin(storage, gw, CFG)
    pipeline = Pipeline(storage=storage, gateway=gw, config=CFG,
                        banlist_check=cas_result(False), llm_classify=ham())
    reporter = ReportHandler(storage=storage, gateway=gw)
    dp = build_dispatcher(bot=bot, storage=storage, gateway=gw, config=CFG,
                          pipeline=pipeline, admin=admin, reporter=reporter)

    now = datetime.datetime.now(datetime.timezone.utc)
    spammer = TgUser(id=778, is_bot=False, first_name="Спамер")
    reply = Message(
        message_id=51, date=now, chat=Chat(id=CFG.admin_chat_id, type="supergroup"),
        from_user=TgUser(id=1, is_bot=False, first_name="dwl"), text="казино тут",
        forward_origin=MessageOriginUser(type="user", date=now, sender_user=spammer),
    )
    command = Message(
        message_id=52, date=now, chat=Chat(id=CFG.admin_chat_id, type="supergroup"),
        from_user=TgUser(id=1, is_bot=False, first_name="dwl"),
        message_thread_id=77, text="/spam", reply_to_message=reply,
    )

    await dp.feed_update(bot, Update(update_id=2, message=command))
    await bot.session.close()

    assert gw.banned == [(-100, 778)]
    assert any("вручную" in m["text"].lower() for m in gw.topic_messages)


@pytest.mark.parametrize("arg,enabled", [("on", True), ("off", False), ("maybe", True)])
async def test_cleanup_command_uses_linked_chat(storage, arg, enabled):
    """FR-029: настройка меняется через настоящий маршрут команды в топике."""
    import datetime
    from aiogram.types import Chat, Message, Update, User

    storage.add_chat(-100, 77, "Первый чат")
    storage.add_chat(-200, 88, "Второй чат")
    storage.set_cleanup(-100, True)
    gw = FakeGateway()
    bot = Bot(FAKE_TOKEN)
    pipeline = Pipeline(storage=storage, gateway=gw, config=CFG,
                        banlist_check=cas_result(False), llm_classify=ham())
    dp = build_dispatcher(bot=bot, storage=storage, gateway=gw, config=CFG,
                          pipeline=pipeline, admin=Admin(storage, gw, CFG),
                          reporter=ReportHandler(storage=storage, gateway=gw))
    command = Message(
        message_id=42, date=datetime.datetime.now(datetime.timezone.utc),
        chat=Chat(id=CFG.admin_chat_id, type="supergroup"),
        from_user=User(id=1, is_bot=False, first_name="Админ"),
        message_thread_id=77, text=f"/cleanup {arg}",
    )
    try:
        await dp.feed_update(bot, Update(update_id=1, message=command))
    finally:
        await bot.session.close()
    assert storage.get_chat(-100).cleanup is enabled
    assert storage.get_chat(-200).cleanup is False
    assert gw.topic_messages[-1]["topic_id"] == 77
    if arg == "maybe":
        assert "Использование" in gw.topic_messages[-1]["text"]

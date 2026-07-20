"""Тесты переходника защищаемого чата (process_message) без сети.

Fake-message - лёгкий SimpleNamespace со всеми полями, которые читает
to_incoming; fake-bot возвращает "не админ" через исключение get_chat_member.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spamogon.config import Config
from spamogon.handlers.bot import process_message
from spamogon.models import UserStatus
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway, cas_result, ham, spam

CFG = Config(
    bot_token="t",
    admin_chat_id=-500,
    owner_id=1,
    llm_base_url="http://llm",
    llm_model="m",
    llm_token="k",
    newcomer_threshold=3,
)


class FakeBot:
    """get_chat_member падает -> _is_privileged трактует как обычного участника."""

    async def get_chat_member(self, chat_id, user_id):
        raise RuntimeError("no network in tests")


def _user(uid=555, name="Вася", username="vasya", is_bot=False):
    return SimpleNamespace(id=uid, full_name=name, username=username, is_bot=is_bot)


def _msg(**kw):
    base = dict(
        chat=SimpleNamespace(id=-100, type="supergroup", title="Чат"),
        from_user=_user(),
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


def _pipe(storage, gw, llm):
    return Pipeline(
        storage=storage,
        gateway=gw,
        config=CFG,
        cas_check=cas_result(False),
        llm_classify=llm,
        clock=lambda: 1000.0,
    )


@pytest.fixture
def chat(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")


async def test_newcomer_slash_message_is_checked(storage, chat):
    # A1: '/x реклама' от новичка в защищаемом чате не должно минуть лесенку.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    await process_message(
        _msg(text="/x реклама"), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG
    )
    assert storage.get_or_create_user(-100, 555).msg_count == 1
    assert storage.stats(-100, now=1000)["all"]["checked"] == 1


async def test_newcomer_slash_spam_is_banned(storage, chat):
    # A1: '/x <спам>' - реальный спам должен приводить к бану, а не пропуску.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam("реклама"))
    await process_message(
        _msg(text="/куплю реклама"), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG
    )
    assert gw.banned == [(-100, 555)]


async def test_edit_does_not_increment_clean_counter(storage, chat):
    # A4: одно чистое сообщение + два его edit != три чистых -> не approve.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text="привет")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG, is_edit=False)
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG, is_edit=True)
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG, is_edit=True)
    user = storage.get_or_create_user(-100, 555)
    assert user.msg_count == 1
    assert user.status == UserStatus.NEWCOMER


async def test_edit_still_detects_spam(storage, chat):
    # A4: edit перепроверяется - спам в отредактированном сообщении банится.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam("казино"))
    await process_message(
        _msg(text="казино"), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG, is_edit=True
    )
    assert gw.banned == [(-100, 555)]


# --- этап-2: approved-пользователь идёт через hard-фильтр -------------------


async def test_approved_hard_hit_routes_to_veteran_alert(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    storage.approve_user(-100, 555)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    await process_message(
        _msg(text="лучшее казино рунета"), bot=FakeBot(), storage=storage,
        pipeline=pipe, config=CFG,
    )
    # алерт с кнопками ушёл, бана нет
    assert gw.banned == []
    assert len(gw.topic_messages) == 1
    assert "казино" in gw.topic_messages[-1]["text"]


async def test_approved_clean_message_no_side_effects(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    storage.approve_user(-100, 555)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=spam())  # даже "злой" LLM не должен быть вызван
    await process_message(
        _msg(text="подскажите как настроить"), bot=FakeBot(), storage=storage,
        pipeline=pipe, config=CFG,
    )
    assert gw.topic_messages == [] and gw.banned == []


# --- прокидка имени топика в LLM-контекст -----------------------------------


async def test_topic_rename_service_message_updates_cache(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    m = _msg(text=None, message_thread_id=55, is_topic_message=True)
    m.forum_topic_edited = SimpleNamespace(name="Новое имя")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.get_topic_name(-100, 55) == "Новое имя"
    # служебное сообщение не считается сообщением новичка
    assert storage.get_or_create_user(-100, 555).msg_count == 0


async def test_topic_name_harvested_from_thread_root_reply(storage):
    # Имя существующего топика добывается из reply на корень треда.
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    m = _msg(text="привет", message_thread_id=55, is_topic_message=True)
    m.reply_to_message = SimpleNamespace(forum_topic_created=SimpleNamespace(name="Помощь"))
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.get_topic_name(-100, 55) == "Помощь"


async def test_message_in_known_topic_feeds_llm_with_name(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    storage.set_topic_name(-100, 55, "Барахолка")
    seen = {}

    async def llm(text, signals, system_prompt):
        seen["signals"] = signals
        from spamogon.detection.llm import LlmVerdict
        return LlmVerdict(False, "")

    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=llm)
    m = _msg(text="продам колесо", message_thread_id=55, is_topic_message=True)
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert seen["signals"].topic_name == "Барахолка"


async def test_late_root_reply_does_not_revert_rename(storage):
    # codex-HIGH: forum_topic_created в reply на корень несет ИСХОДНОЕ имя -
    # после rename поздний reply не должен откатывать новое имя (seed-if-absent).
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    storage.set_topic_name(-100, 55, "Новое имя")  # после rename
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    m = _msg(text="привет", message_thread_id=55, is_topic_message=True)
    m.reply_to_message = SimpleNamespace(forum_topic_created=SimpleNamespace(name="Старое имя"))
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.get_topic_name(-100, 55) == "Новое имя"


async def test_no_harvest_for_unprotected_chat(storage):
    # codex: имена не копятся из чатов, не привязанных /addchat.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    m = _msg(text=None, message_thread_id=55, is_topic_message=True)
    m.forum_topic_edited = SimpleNamespace(name="Имя")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.get_topic_name(-100, 55) is None


async def test_thread_without_topic_flag_gets_no_topic_name(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    storage.set_topic_name(-100, 55, "Барахолка")
    seen = {}

    async def llm(text, signals, system_prompt):
        seen["signals"] = signals
        from spamogon.detection.llm import LlmVerdict
        return LlmVerdict(False, "")

    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=llm)
    m = _msg(text="привет", message_thread_id=55)  # is_topic_message отсутствует
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert seen["signals"].topic_name is None


# --- этап-2 R6: @username-модерация -----------------------------------------


async def test_process_message_remembers_username(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    await process_message(_msg(), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.lookup_username(-100, "vasya") == 555


def test_resolve_target_by_username(storage):
    from spamogon.handlers.bot import _resolve_target
    from types import SimpleNamespace as NS

    storage.get_or_create_user(-100, 555)
    storage.remember_username(-100, 555, "vasya")
    msg = NS(reply_to_message=None)
    cmd = NS(args="@vasya")
    assert _resolve_target(msg, cmd, storage=storage, chat_id=-100) == 555
    cmd2 = NS(args="@unknown")
    assert _resolve_target(msg, cmd2, storage=storage, chat_id=-100) is None


async def test_username_removed_clears_mapping(storage):
    # R6-fix: юзер снес username - резолв @name больше не бьет по нему.
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=ham())
    await process_message(_msg(), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.lookup_username(-100, "vasya") == 555
    m2 = _msg(from_user=_user(username=None))
    await process_message(m2, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.lookup_username(-100, "vasya") is None

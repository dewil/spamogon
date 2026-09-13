"""Тесты переходника защищаемого чата (process_message) без сети.

Fake-message - лёгкий SimpleNamespace со всеми полями, которые читает
to_incoming; fake-bot возвращает "не админ" через исключение get_chat_member.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spamogon.config import Config
from spamogon.handlers.bot import process_message, to_incoming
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

    id = 123456

    async def get_chat_member(self, chat_id, user_id):
        raise RuntimeError("no network in tests")


class MemberBot(FakeBot):
    # Раунд 2: штатный вход требует известного статуса; исключение теперь
    # означает отказ от проверки, а не подтверждение отсутствия привилегий.
    async def get_chat_member(self, chat_id, user_id):
        return SimpleNamespace(status="member")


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
        sender_chat=None,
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
        banlist_check=cas_result(False),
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


# --- этап-3 FR-015: аккаунты-боты идут через лесенку --------------------------


class AdminBot(FakeBot):
    """get_chat_member -> administrator: бот-участник является админом чата."""

    async def get_chat_member(self, chat_id, user_id):
        return SimpleNamespace(status="administrator")


async def test_bot_member_spam_is_banned(storage, chat):
    # FR-015 (инцидент 2026-07-24): спам бота-участника детектится и банится.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam("вербовка на обнал"))
    m = _msg(from_user=_user(uid=900, name="SpamBot", username="xx_bot", is_bot=True), text="обнал 6000/день")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == [(-100, 900)]
    assert gw.deleted == [(-100, 9)]


async def test_bot_clean_messages_checked_but_never_auto_approved(storage, chat):
    # FR-015: бот не копит авто-approve - каждое сообщение проверяется заново,
    # но сами проверки видимы в событиях (урок инцидента - не слепые зоны).
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(from_user=_user(uid=900, username="util_bot", is_bot=True), text="отчет готов")
    for _ in range(5):
        await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert storage.stats(-100, now=1000)["all"]["checked"] == 5
    user = storage.get_or_create_user(-100, 900)
    assert user.msg_count == 0 and user.status == UserStatus.NEWCOMER


async def test_bot_spam_in_watch_mode_only_reports(storage, chat):
    # FR-015: watch-режим для ботов - только отчет, без действий.
    storage.set_watch(-100, True)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam())
    m = _msg(from_user=_user(uid=900, username="xx_bot", is_bot=True), text="обнал")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == [] and gw.deleted == []
    assert len(gw.reports) == 1


async def test_sender_chat_post_still_skipped(storage, chat):
    # Гвард FR-015: скип sender_chat проверяется ПЕРВЫМ - анонимный админ
    # (@GroupAnonymousBot + sender_chat) не попадает под детекцию ботов.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam())  # "злой" LLM не должен быть вызван
    m = _msg(
        from_user=_user(uid=1087968824, name="Group", username="GroupAnonymousBot", is_bot=True),
        sender_chat=SimpleNamespace(id=-100, title="Чат"),
        text="пост от имени группы",
    )
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == [] and gw.deleted == [] and gw.reports == []


async def test_approved_bot_acts_as_whitelisted(storage, chat):
    # Гвард FR-015: /approve <bot_id> = белый список; чистый approved-бот
    # идет по veteran-пути без алертов и банов.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam())
    storage.get_or_create_user(-100, 900)
    storage.approve_user(-100, 900)
    m = _msg(from_user=_user(uid=900, username="util_bot", is_bot=True), text="важное объявление")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == [] and gw.topic_messages == []


async def test_admin_bot_not_checked(storage, chat):
    # Гвард FR-015: бот-админ чата привилегирован - лесенка пропускает.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam())
    m = _msg(from_user=_user(uid=901, username="mod_bot", is_bot=True), text="объявление")
    await process_message(m, bot=AdminBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == []


# --- этап-3 FR-016: алерт на добавление бота ----------------------------------


async def test_bot_added_by_member_alerts_topic(storage, chat):
    # FR-016: бот, добавленный непривилегированным участником, - алерт с кнопками.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=900, name="XBot", username="x_bot", is_bot=True)])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert len(gw.topic_messages) == 1
    alert = gw.topic_messages[0]
    assert "x_bot" in alert["text"] and "Вася" in alert["text"]  # кто и кого
    assert "не админ" in alert["text"]  # роль добавившего - часть сигнала
    labels = [b[0] for b in alert["buttons"]]
    cbs = [b[1] for b in alert["buttons"]]
    assert "Забанить бота" in labels
    assert f"rban:-100:900" in cbs and f"rign:-100:900" in cbs
    # сервисное сообщение не идет в лесенку и не создает user-запись
    assert gw.banned == [] and storage.get_or_create_user(-100, 900).msg_count == 0


async def test_bot_added_by_admin_also_alerts(storage, chat):
    # FR-016 (решение dwl 2026-07-30): уведомлять о ЛЮБОМ вошедшем боте, даже
    # добавленном админом - бот может читать диалоги, админ мог не подумать.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=900, username="x_bot", is_bot=True)])
    await process_message(m, bot=AdminBot(), storage=storage, pipeline=pipe, config=CFG)
    assert len(gw.topic_messages) == 1
    text = gw.topic_messages[0]["text"]
    assert "x_bot" in text
    # роль добавившего различима: тут админ, а не "не админ"
    assert "админ" in text and "не админ" not in text


async def test_several_bots_added_alert_each(storage, chat):
    # FR-016: пачка ботов одним апдейтом - алерт на каждого, ни один не теряется.
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[
        _user(uid=900, username="a_bot", is_bot=True),
        _user(uid=901, username="b_bot", is_bot=True),
    ])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert len(gw.topic_messages) == 2
    joined = " ".join(t["text"] for t in gw.topic_messages)
    assert "a_bot" in joined and "b_bot" in joined


async def test_human_added_no_alert(storage, chat):
    # FR-016: добавление человека - не событие (алерт только про ботов).
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=902, username="dude", is_bot=False)])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.topic_messages == []


async def test_bot_added_in_unregistered_chat_no_alert(storage):
    # FR-016: чат без /addchat - бот молчит (некуда и незачем алертить).
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=900, username="x_bot", is_bot=True)])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.topic_messages == []


async def test_edit_detect_report_marked_as_edit(storage, chat):
    # Сквозной путь: правка сообщения новичка перепроверяется (A-003) и ее
    # отчет помечен маркером - иначе два похожих отчета не различить.
    storage.set_watch(-100, True)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam("реклама услуг"))
    m = _msg(text="уборка за 1000 в час")
    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG, is_edit=True)
    assert len(gw.reports) == 1
    assert "после правки" in gw.reports[0]["text"].lower()


async def test_new_message_report_has_no_edit_marker(storage, chat):
    storage.set_watch(-100, True)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, spam("реклама услуг"))
    await process_message(_msg(text="уборка за 1000"), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert "после правки" not in gw.reports[0]["text"].lower()


# --- FR-023: капча на входе ---------------------------------------------------


async def test_human_join_triggers_captcha(storage, chat):
    # Человек вошел в чат с включенной капчей - мут и кнопка в самом чате.
    storage.set_captcha(-100, True)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=902, name="Новичок", is_bot=False)])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert (-100, 902) in gw.muted
    assert gw.chat_messages and gw.chat_messages[-1]["chat_id"] == -100
    assert storage.has_pending_captcha(-100, 902) is True


async def test_bot_join_does_not_get_captcha(storage, chat):
    # Боту капча не нужна - для него есть алерт о добавлении (FR-016).
    storage.set_captcha(-100, True)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=900, username="x_bot", is_bot=True)])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.muted == [] and storage.has_pending_captcha(-100, 900) is False


async def test_join_without_captcha_flag_is_untouched(storage, chat):
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    m = _msg(text=None, new_chat_members=[_user(uid=902, is_bot=False)])
    await process_message(m, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.muted == [] and gw.chat_messages == []


def test_to_incoming_carries_reply_context():
    # FR-025: текст цитируемого сообщения попадает в доменную модель.
    m = _msg(text="Беру)")
    m.reply_to_message = SimpleNamespace(
        text="Продам ssd 1tb", caption=None, forum_topic_created=None
    )
    inc = to_incoming(m)
    assert inc.is_reply is True
    assert inc.reply_to_text == "Продам ssd 1tb"


def test_topic_root_reply_is_not_a_reply():
    # Первое сообщение в топике несет reply на корень треда - это не ответ
    # участнику, и контекстом для LLM быть не может.
    m = _msg(text="привет", message_thread_id=55, is_topic_message=True)
    m.reply_to_message = SimpleNamespace(
        text=None, caption=None, forum_topic_created=SimpleNamespace(name="Помощь")
    )
    inc = to_incoming(m)
    assert inc.is_reply is False
    assert inc.reply_to_text is None


async def test_owner_message_is_not_checked(storage):
    # US-004: владелец не проходит лесенку - даже если LLM скажет "спам".
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    gw = FakeGateway()
    pipe = _pipe(storage, gw, llm=spam())
    m = _msg(from_user=_user(uid=CFG.owner_id), text="что угодно")

    await process_message(m, bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)

    assert gw.banned == [] and gw.deleted == [] and gw.reports == []
    assert storage.get_or_create_user(-100, CFG.owner_id).msg_count == 0


@pytest.mark.parametrize("watch", [False, True])
async def test_join_hit_skips_captcha_and_cleanup_follows_bot_alert(storage, chat, watch):
    # FR-028/029: проверяем переходник целиком, включая смешанное событие входа.
    from spamogon.detection.ladder import BanlistHit

    events = []

    class Gateway(FakeGateway):
        async def ban_member(self, chat_id, user_id):
            events.append(("ban", user_id))
            return await super().ban_member(chat_id, user_id)

        async def send_report(self, *args, **kwargs):
            events.append(("report", None))
            return await super().send_report(*args, **kwargs)

        async def mute_member(self, chat_id, user_id):
            events.append(("captcha", user_id))
            return await super().mute_member(chat_id, user_id)

        async def send_topic_message(self, *args, **kwargs):
            events.append(("bot_alert", None))
            return await super().send_topic_message(*args, **kwargs)

        async def delete_message(self, chat_id, message_id):
            events.append(("delete", message_id))
            return await super().delete_message(chat_id, message_id)

    async def check(uid):
        events.append(("check", uid))
        return BanlistHit("lols") if uid in (901, 903) else None

    gw = Gateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=check, llm_classify=ham())
    storage.set_captcha(-100, True)
    storage.set_cleanup(-100, True)
    storage.set_watch(-100, watch)
    message = _msg(text=None, new_chat_members=[
        _user(uid=901), _user(uid=902), _user(uid=903, is_bot=True),
    ])
    await process_message(message, bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert [uid for kind, uid in events if kind == "check"] == [901, 902, 903]
    assert gw.banned == ([] if watch else [(-100, 901), (-100, 903)])
    assert gw.muted == ([] if watch else [(-100, 902)])
    if not watch:
        assert events.index(("check", 902)) < events.index(("captcha", 902))
    assert len(gw.reports) == 2 and all("lols" in r["text"] for r in gw.reports)
    assert events[-2:] == [("bot_alert", None), ("delete", 9)]
    assert gw.deleted == [(-100, 9)]


@pytest.mark.parametrize("cleanup", [False, True])
@pytest.mark.parametrize("event", ["join", "leave", "title"])
async def test_cleanup_only_join_and_leave_when_enabled(storage, chat, cleanup, event):
    storage.set_cleanup(-100, cleanup)
    gw = FakeGateway()
    pipe = _pipe(storage, gw, ham())
    changes = {"join": {"new_chat_members": [_user(uid=902)]},
               "leave": {"left_chat_member": _user(uid=902)},
               "title": {"new_chat_title": "Новое имя"}}
    await process_message(_msg(text=None, **changes[event]), bot=MemberBot(),
                          storage=storage, pipeline=pipe, config=CFG)
    assert gw.deleted == ([(-100, 9)] if cleanup and event != "title" else [])


async def test_failed_join_checks_still_allow_captcha_alert_and_cleanup(storage, chat):
    async def unavailable(uid):
        raise RuntimeError("списки недоступны")

    storage.set_cleanup(-100, True)
    storage.set_captcha(-100, True)
    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=unavailable, llm_classify=ham())
    await process_message(_msg(text=None, new_chat_members=[_user(uid=902), _user(uid=903, is_bot=True)]),
                          bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == []
    assert gw.muted == [(-100, 902)]
    assert gw.topic_messages and gw.deleted == [(-100, 9)]


async def test_anonymous_adder_does_not_hide_join_event(storage, chat):
    seen = []

    async def check(uid):
        seen.append(uid)
        return None

    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=check, llm_classify=ham())
    await process_message(_msg(text=None, sender_chat=SimpleNamespace(id=-100),
                               new_chat_members=[_user(uid=902)]),
                          bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG)
    assert seen == [902]


async def test_privileged_join_is_exempt_but_bot_alert_remains(storage, chat):
    class AdminBot(FakeBot):
        async def get_chat_member(self, chat_id, user_id):
            return SimpleNamespace(status="administrator")

    async def check(uid):
        pytest.fail("FR-002: админа не проверяем")

    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=check, llm_classify=ham())
    storage.set_captcha(-100, True)
    await process_message(_msg(text=None, new_chat_members=[_user(uid=902, is_bot=True)]),
                          bot=AdminBot(), storage=storage, pipeline=pipe, config=CFG)
    assert gw.banned == [] and gw.muted == []
    assert gw.topic_messages


async def test_join_unknown_privileges_does_not_ban_but_keeps_alert_and_cleanup(storage, chat, caplog):
    from spamogon.detection.ladder import BanlistHit

    checked = []

    async def hit(uid):
        checked.append(uid)
        return BanlistHit("lols")

    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=hit, llm_classify=spam())
    storage.set_captcha(-100, True)
    storage.set_cleanup(-100, True)
    await process_message(
        _msg(text=None, new_chat_members=[_user(uid=902), _user(uid=903, is_bot=True)]),
        bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG,
    )
    assert checked == [] and gw.banned == [] and gw.muted == []
    assert gw.topic_messages and gw.deleted == [(-100, 9)]
    assert "неизвестны права" in caplog.text and "902" in caplog.text


async def test_message_unknown_privileges_still_uses_ladder(storage, chat):
    from spamogon.detection.ladder import BanlistHit

    checked = []

    async def hit(uid):
        checked.append(uid)
        return BanlistHit("cas")

    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=hit, llm_classify=ham())
    await process_message(_msg(), bot=FakeBot(), storage=storage, pipeline=pipe, config=CFG)
    assert checked == [555] and gw.banned == [(-100, 555)]


@pytest.mark.parametrize("lookup_fails", [False, True])
async def test_own_bot_join_skips_lookup_and_banlist(storage, chat, lookup_fails):
    from spamogon.detection.ladder import BanlistHit

    looked_up, checked = [], []

    class Bot(MemberBot):
        async def get_chat_member(self, chat_id, user_id):
            looked_up.append(user_id)
            if lookup_fails:
                raise RuntimeError("Telegram offline")
            return await super().get_chat_member(chat_id, user_id)

    async def hit(uid):
        checked.append(uid)
        return BanlistHit("lols")

    bot = Bot()
    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=hit, llm_classify=spam())
    await process_message(_msg(text=None, new_chat_members=[_user(uid=bot.id, is_bot=True)]),
                          bot=bot, storage=storage, pipeline=pipe, config=CFG)
    assert bot.id not in looked_up and checked == [] and gw.banned == []
    assert gw.topic_messages  # FR-016: исключение из детекции не отменяет алерт.


@pytest.mark.parametrize("failure_at", ["ban", "captcha"])
async def test_one_join_failure_keeps_other_members_and_alert_but_skips_cleanup(
    storage, chat, caplog, failure_at,
):
    from spamogon.detection.ladder import BanlistHit

    checked = []

    class Gateway(FakeGateway):
        async def ban_member(self, chat_id, user_id):
            if user_id == 901 and failure_at == "ban":
                raise RuntimeError("сбой первого бана")
            return await super().ban_member(chat_id, user_id)

    async def check(uid):
        checked.append(uid)
        if uid == 901 and failure_at == "captcha":
            return None
        return BanlistHit("lols")

    gw = Gateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=check, llm_classify=ham())
    if failure_at == "captcha":
        async def failed_captcha(chat_id, user_id, name):
            raise RuntimeError("сбой первой капчи")
        pipe.challenge_captcha = failed_captcha
    storage.set_cleanup(-100, True)
    await process_message(
        _msg(text=None, new_chat_members=[_user(uid=901), _user(uid=902, is_bot=True)]),
        bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG,
    )
    assert checked == [901, 902]
    assert gw.banned == [(-100, 902)]
    assert gw.reports and gw.topic_messages
    # Сверка раунда 3: обработка входа оказалась неполной, поэтому сервисное
    # сообщение остается - след события полезнее чистоты ленты, когда
    # неизвестно, проверен ли вошедший.
    assert gw.deleted == []
    assert "сбой проверки входа" in caplog.text and "901" in caplog.text
    assert "уборка сервисного сообщения пропущена" in caplog.text


async def _never_hit(uid):
    return None


async def test_bot_alert_failure_does_not_break_handler_and_skips_cleanup(storage, chat, caplog):
    # Исключение из алерта о боте не должно уносить обработчик целиком; уборка
    # при этом пропускается по тому же правилу, что и при сбое участника.
    gw = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=_never_hit, llm_classify=ham())

    async def failing_alert(*a, **kw):
        raise RuntimeError("сбой алерта")

    pipe.alert_bot_added = failing_alert
    storage.set_cleanup(-100, True)

    await process_message(
        _msg(text=None, new_chat_members=[_user(uid=903, is_bot=True)]),
        bot=MemberBot(), storage=storage, pipeline=pipe, config=CFG,
    )

    assert gw.deleted == []
    assert "сбой алерта о боте" in caplog.text

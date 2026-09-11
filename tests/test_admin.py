import asyncio

import pytest

from spamogon.admin import Admin
from spamogon.config import Config
from tests.fakes import FakeGateway


class SleepyGateway(FakeGateway):
    """create_topic уступает управление - воспроизводит гонку двух /addchat."""

    async def create_topic(self, title):
        await asyncio.sleep(0)
        return await super().create_topic(title)

OWNER = 42
GENERAL = 1  # топик "General" админ-чата

CFG = Config(
    bot_token="t",
    admin_chat_id=-500,
    owner_id=OWNER,
    llm_base_url="http://llm",
    llm_model="m",
    llm_token="k",
    newcomer_threshold=3,
)


@pytest.fixture
def gw():
    return FakeGateway()


@pytest.fixture
def admin(storage, gw):
    return Admin(storage, gw, CFG)


# --- US-001 -----------------------------------------------------------------


async def test_addchat_registers_pending_and_creates_topic(storage, gw, admin):
    storage.add_pending_chat(-100, "Мой чат")
    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)
    assert gw.created_topics == ["Мой чат"]
    chat = storage.get_chat(-100)
    assert chat is not None and chat.title == "Мой чат"
    # Новый чат регистрируется в обучении (watch): бот ещё не знает участников,
    # в боевом мог бы забанить старожила, которого просто не видел. /watch off -
    # оператор переводит в боевой, когда обкатал.
    assert chat.watch is True
    assert storage.list_pending_chats() == []  # больше не pending
    assert "Мой чат" in gw.topic_messages[-1]["text"]


async def test_help_lists_capabilities_and_commands(storage, gw, admin):
    await admin.help(GENERAL)
    text = gw.topic_messages[-1]["text"]
    # интро о том, что бот делает, и ключевые команды каждой группы
    assert "Спамогон" in text
    for cmd in ("/addchat", "/chats", "/watch", "/stats", "/setprompt", "/report"):
        assert cmd in text
    assert "обучени" in text.lower()  # объясняет режим обучения
    # справка - краткая, поэтому обязана вести к полному руководству
    assert "docs/commands.md" in text


async def test_addchat_mapping_survives_restart(storage, gw, admin):
    storage.add_pending_chat(-100, "Чат")
    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)
    topic_id = storage.get_chat(-100).topic_id
    # маппинг chat_id<->topic_id читается обратно (переживает рестарт - он в БД)
    assert storage.get_chat_by_topic(topic_id).chat_id == -100


async def test_addchat_only_owner(storage, gw, admin):
    storage.add_pending_chat(-100, "Чат")
    await admin.addchat(issuer_id=999, reply_topic=GENERAL)
    assert gw.created_topics == []
    assert storage.get_chat(-100) is None
    assert "владельц" in gw.topic_messages[-1]["text"].lower()


async def test_addchat_no_pending_gives_hint(storage, gw, admin):
    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)
    assert gw.created_topics == []
    assert "нет новых чатов" in gw.topic_messages[-1]["text"].lower()


async def test_addchat_idempotent_existing_chat_not_duplicated(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.add_pending_chat(-100, "Чат")
    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)
    assert gw.created_topics == []  # топик уже есть
    assert storage.get_chat(-100).topic_id == 7


async def test_chats_active_shows_action(storage, gw, admin):
    # Боевой чат: действие (ban/mute) реально применяется - показываем его.
    storage.add_chat(-100, topic_id=7, title="Актив")
    await admin.list_chats(reply_topic=GENERAL)
    text = gw.topic_messages[-1]["text"]
    assert "Актив" in text and "боевой" in text and "действие: ban" in text


async def test_chats_active_mute_shows_mute(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Актив")
    storage.set_action(-100, "mute")
    await admin.list_chats(reply_topic=GENERAL)
    text = gw.topic_messages[-1]["text"]
    assert "действие: mute" in text


async def test_chats_watch_does_not_show_active_action(storage, gw, admin):
    # В watch-режиме action мёртв (pipeline банит/мутит только вне watch),
    # поэтому "действие: ban" вводит в заблуждение - его тут быть не должно.
    storage.add_chat(-200, topic_id=8, title="Обкатка")
    storage.set_watch(-200, True)
    await admin.list_chats(reply_topic=GENERAL)
    text = gw.topic_messages[-1]["text"]
    assert "Обкатка" in text and "watch" in text
    assert "только отчеты" in text
    assert "действие:" not in text


async def test_chats_empty(storage, gw, admin):
    await admin.list_chats(reply_topic=GENERAL)
    assert "нет подключенных" in gw.topic_messages[-1]["text"].lower()


async def test_delchat_owner_removes_mapping(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.delchat(issuer_id=OWNER, chat_id=-100, reply_topic=GENERAL)
    assert storage.get_chat(-100) is None


async def test_delchat_only_owner(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.delchat(issuer_id=999, chat_id=-100, reply_topic=GENERAL)
    assert storage.get_chat(-100) is not None


async def test_delchat_returns_chat_to_pending(storage, gw, admin):
    # C4: после /delchat чат снова доступен для привязки (бот всё ещё в нём,
    # нового my_chat_member не будет) - возвращаем в pending.
    storage.add_chat(-100, topic_id=7, title="Мой чат")
    await admin.delchat(issuer_id=OWNER, chat_id=-100, reply_topic=GENERAL)
    assert storage.get_chat(-100) is None
    assert (-100, "Мой чат") in storage.list_pending_chats()


async def test_addchat_race_creates_single_topic(storage):
    # C4: два конкурентных /addchat не должны создавать два топика/orphan.
    gw = SleepyGateway()
    admin = Admin(storage, gw, CFG)
    storage.add_pending_chat(-100, "Чат")
    await asyncio.gather(
        admin.addchat(issuer_id=OWNER, reply_topic=GENERAL),
        admin.addchat(issuer_id=OWNER, reply_topic=GENERAL),
    )
    assert len(gw.created_topics) == 1
    assert len(storage.list_chats()) == 1


# --- US-002 -----------------------------------------------------------------


async def test_watch_on_sets_flag_and_confirms_in_topic(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.watch(chat_id=-100, on=True)
    assert storage.get_chat(-100).watch is True
    assert gw.topic_messages[-1]["topic_id"] == 7
    assert "watch" in gw.topic_messages[-1]["text"].lower()


async def test_watch_off_returns_to_battle_mode(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.set_watch(-100, True)
    await admin.watch(chat_id=-100, on=False)
    assert storage.get_chat(-100).watch is False
    assert "боев" in gw.topic_messages[-1]["text"].lower()


# --- US-005 -----------------------------------------------------------------


async def test_unban_button_unbans_approves_and_notes_admin(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.ban_user(-100, 555)
    await admin.unban_button(chat_id=-100, user_id=555, admin_name="Петя")
    assert gw.unbanned == [(-100, 555)]
    assert storage.get_or_create_user(-100, 555).status.value == "approved"
    note = gw.topic_messages[-1]
    assert note["topic_id"] == 7 and "Петя" in note["text"]


async def test_unban_button_counts_as_false_positive_in_stats(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.unban_button(chat_id=-100, user_id=555, admin_name="Петя")
    assert storage.stats(-100, now=1000)["all"]["unbans"] == 1


# --- US-006 -----------------------------------------------------------------


async def test_setprompt_saves_and_show_returns_it(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.set_prompt(chat_id=-100, text="в этом чате обменники - спам")
    assert storage.get_chat(-100).llm_prompt == "в этом чате обменники - спам"
    await admin.show_prompt(chat_id=-100)
    assert "обменники" in gw.topic_messages[-1]["text"]


async def test_setprompt_empty_shows_usage(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.set_prompt(chat_id=-100, text="   ")
    assert storage.get_chat(-100).llm_prompt is None
    assert "setprompt" in gw.topic_messages[-1]["text"].lower()


# --- US-007 -----------------------------------------------------------------


async def test_stopwords_add_list_del(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.stopwords(chat_id=-100, sub="add", phrase="казино")
    assert storage.list_stopwords(-100) == ["казино"]
    await admin.stopwords(chat_id=-100, sub="list")
    assert "казино" in gw.topic_messages[-1]["text"]
    await admin.stopwords(chat_id=-100, sub="del", phrase="казино")
    assert storage.list_stopwords(-100) == []


async def test_stopwords_add_empty_shows_usage(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.stopwords(chat_id=-100, sub="add", phrase="")
    assert storage.list_stopwords(-100) == []
    assert "использование" in gw.topic_messages[-1]["text"].lower()


async def test_stopwords_unknown_sub_shows_usage(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.stopwords(chat_id=-100, sub="wat")
    assert "add|del|list" in gw.topic_messages[-1]["text"]


# --- US-008 -----------------------------------------------------------------


async def test_ban_bans_deletes_message_and_offers_unban(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя", message_id=42)
    assert gw.banned == [(-100, 555)]
    assert gw.deleted == [(-100, 42)]
    assert storage.get_or_create_user(-100, 555).status.value == "banned"
    msg = gw.topic_messages[-1]
    assert msg["topic_id"] == 7
    assert msg["buttons"] == [("Разбанить", "unban:-100:555")]
    assert storage.stats(-100, now=1000)["all"]["bans"] == 1


async def test_ban_without_message_id_does_not_delete(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя")
    assert gw.deleted == []
    assert gw.banned == [(-100, 555)]


async def test_ban_failure_reports_no_ban_event(storage):
    gw = FakeGateway(ban_ok=False)
    admin = Admin(storage, gw, CFG)
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя")
    assert "не удалось" in gw.topic_messages[-1]["text"].lower()
    assert storage.stats(-100, now=1000)["all"]["bans"] == 0


async def test_spam_bans_author_and_deletes_original(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.spam(chat_id=-100, user_id=555, admin_name="Петя", message_id=42)
    assert gw.banned == [(-100, 555)]
    assert gw.deleted == [(-100, 42)]
    assert "спам" in gw.topic_messages[-1]["text"].lower()


# --- этап-3 FR-017: прежний статус цели в отчете ручного бана -----------------


async def test_manual_ban_reports_member_status(storage, gw, admin):
    # FR-017: обычный кейс - цель была участником, строка статуса в отчете.
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя")
    assert "до бана: участник" in gw.topic_messages[-1]["text"].lower()


async def test_manual_ban_warns_already_banned(storage, gw, admin):
    # FR-017 (инцидент 2026-07-24): повторный бан - явный сигнал, что первый
    # сработал, а оставшиеся сообщения - хвост burst'а, не новый поток.
    storage.add_chat(-100, topic_id=7, title="Чат")
    gw.member_status[(-100, 555)] = "kicked"
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя")
    assert "уже был забанен" in gw.topic_messages[-1]["text"].lower()


async def test_manual_ban_warns_not_member(storage, gw, admin):
    # FR-017: бан id, которого нет в чате, - предупреждение "не ту сущность?".
    storage.add_chat(-100, topic_id=7, title="Чат")
    gw.member_status[(-100, 555)] = "left"
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя")
    t = gw.topic_messages[-1]["text"].lower()
    assert "не был участником" in t and "другого аккаунта" in t


async def test_unban_command_unbans_and_approves(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.ban_user(-100, 555)
    await admin.unban(chat_id=-100, user_id=555, admin_name="Петя")
    assert gw.unbanned == [(-100, 555)]
    assert storage.get_or_create_user(-100, 555).status.value == "approved"
    assert storage.stats(-100, now=1000)["all"]["unbans"] == 1


async def test_unban_failure_keeps_banned_and_reports_error(storage):
    # B5: неудачный unban (нет прав) не должен рапортоваться успехом.
    gw = FakeGateway(unban_ok=False)
    admin = Admin(storage, gw, CFG)
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.ban_user(-100, 555)
    await admin.unban(chat_id=-100, user_id=555, admin_name="Петя")
    assert storage.get_or_create_user(-100, 555).status.value == "banned"
    assert storage.stats(-100, now=1000)["all"]["unbans"] == 0
    assert "не удалось" in gw.topic_messages[-1]["text"].lower()


async def test_unban_button_failure_keeps_banned(storage):
    # B5: та же честность для инлайн-кнопки «Разбанить».
    gw = FakeGateway(unban_ok=False)
    admin = Admin(storage, gw, CFG)
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.ban_user(-100, 555)
    await admin.unban_button(chat_id=-100, user_id=555, admin_name="Петя")
    assert storage.get_or_create_user(-100, 555).status.value == "banned"
    assert "не удалось" in gw.topic_messages[-1]["text"].lower()


async def test_approve_without_unban(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.approve(chat_id=-100, user_id=555)
    assert gw.unbanned == []
    assert storage.get_or_create_user(-100, 555).status.value == "approved"
    assert "одобрен" in gw.topic_messages[-1]["text"].lower()


# --- US-009 (кнопки под жалобой, админ-сторона) -----------------------------


async def test_report_ban_button_bans_author(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.report_ban(chat_id=-100, user_id=555, admin_name="Петя")
    assert gw.banned == [(-100, 555)]
    assert storage.get_or_create_user(-100, 555).status.value == "banned"


async def test_report_ignore_button_just_notes(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.report_ignore(chat_id=-100, user_id=555, admin_name="Петя")
    assert gw.banned == []
    assert "проигнорирована" in gw.topic_messages[-1]["text"].lower()


# --- US-010 -----------------------------------------------------------------


async def test_stats_reports_all_and_window(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.log_event(-100, 1, kind="check", ts=1000)
    storage.log_event(-100, 1, kind="ban", layer="cas", ts=1000)
    storage.log_event(-100, 2, kind="ban", layer="llm", ts=1000)
    storage.log_event(-100, 2, kind="unban", ts=1000)
    storage.log_event(-100, 3, kind="watch_detect", layer="llm", ts=1000)
    await admin.stats(chat_id=-100, now=1000)
    text = gw.topic_messages[-1]["text"]
    assert gw.topic_messages[-1]["topic_id"] == 7
    assert "Чат" in text
    assert "CAS 1" in text and "LLM 1" in text
    assert "разбанов 1" in text
    assert "watch-детектов 1" in text


async def test_stats_unknown_chat_noop(storage, gw, admin):
    await admin.stats(chat_id=-999, now=1000)
    assert gw.topic_messages == []


async def test_mute_from_alert_deletes_mutes_and_offers_unmute(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    storage.approve_user(-100, 555)
    await admin.mute_from_alert(-100, 555, "Админ", message_id=9)
    assert gw.deleted == [(-100, 9)]
    assert gw.muted == [(-100, 555)]
    assert gw.banned == []  # мут - не бан
    note = gw.topic_messages[-1]
    assert "замутил" in note["text"].lower()
    assert note["buttons"] == [("Размутить", "unmute:-100:555")]
    # статус НЕ banned - старожил остается approved
    from spamogon.models import UserStatus
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED


async def test_mute_from_alert_failure_reports_honestly(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    gw.mute_ok = False
    await admin.mute_from_alert(-100, 555, "Админ", message_id=9)
    assert "не удалось" in gw.topic_messages[-1]["text"].lower()
    assert gw.topic_messages[-1]["buttons"] is None


async def test_unmute_button(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    storage.set_muted(-100, 555, True)
    await admin.unmute_button(-100, 555, "Админ")
    assert gw.unmuted == [(-100, 555)]
    assert storage.is_muted(-100, 555) is False
    assert "размутил" in gw.topic_messages[-1]["text"].lower()


async def test_unmute_refuses_banned_user(storage, gw, admin):
    # HIGH (codex): restrictChatMember перезаписывает banned-rights - stale-кнопка
    # "Размутить" сняла бы более поздний бан при BANNED в БД. Отказываем честно.
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.ban_user(-100, 555)
    await admin.unmute_button(-100, 555, "Админ")
    assert gw.unmuted == []
    assert "забанен" in gw.topic_messages[-1]["text"].lower()


async def test_mute_refuses_banned_user(storage, gw, admin):
    # Та же дыра в обратную сторону: mute (restrict) на забаненного снял бы бан.
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.ban_user(-100, 555)
    await admin.mute_from_alert(-100, 555, "Админ", message_id=9)
    assert gw.muted == [] and gw.deleted == []
    assert "забанен" in gw.topic_messages[-1]["text"].lower()


async def test_double_mute_is_noop(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    await admin.mute_from_alert(-100, 555, "Один", message_id=9)
    await admin.mute_from_alert(-100, 555, "Другой", message_id=9)
    assert gw.muted == [(-100, 555)]  # второй клик не мутит повторно
    assert "уже" in gw.topic_messages[-1]["text"].lower()
    assert storage.stats(-100, now=1000)["all"]["mutes"] == 1


async def test_mute_note_honest_when_delete_fails(storage, gw, admin):
    # medium (codex): нотис врал "сообщение удалено" при упавшем delete.
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    gw.delete_ok = False
    await admin.mute_from_alert(-100, 555, "Админ", message_id=9)
    note = gw.topic_messages[-1]["text"].lower()
    assert "удалено" not in note
    assert "вручную" in note


async def test_mute_fallback_notice_when_note_send_fails(storage, gw, admin):
    # HIGH (codex): мут прошел, а нотис с кнопкой не доставлен - юзер замучен
    # без следа. Теперь шлется fallback-нотис с подсказкой /unmute.
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    gw.topic_ok = False
    await admin.mute_from_alert(-100, 555, "Админ", message_id=9)
    assert gw.muted == [(-100, 555)]
    assert any("/unmute" in n["text"] for n in gw.notices)


async def test_unmute_command(storage, gw, admin):
    # /unmute <id> - независимый от кнопки путь восстановления.
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.get_or_create_user(-100, 555)
    storage.set_muted(-100, 555, True)
    await admin.unmute(-100, 555, "Админ")
    assert gw.unmuted == [(-100, 555)]


async def test_stats_counts_mutes(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.log_event(-100, 555, kind="mute", ts=100)
    await admin.stats(-100, now=1000)
    assert "мутов 1" in gw.topic_messages[-1]["text"]


async def test_action_command_switches_mode(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.action(-100, "mute")
    assert storage.get_chat(-100).action == "mute"
    assert "mute" in gw.topic_messages[-1]["text"].lower()
    await admin.action(-100, "ban")
    assert storage.get_chat(-100).action == "ban"


async def test_chats_lists_action_mode(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    storage.set_action(-100, "mute")
    await admin.list_chats(reply_topic=GENERAL)
    assert "mute" in gw.topic_messages[-1]["text"]


async def test_manual_ban_bans_user_in_other_chats(storage, gw, admin):
    # FR-022: ручной бан - решение человека, разносится баном.
    storage.add_chat(-100, topic_id=7, title="Исходный")
    storage.add_chat(-200, topic_id=8, title="Соседний")
    await admin.ban(chat_id=-100, user_id=555, admin_name="Петя")
    assert (-200, 555) in gw.banned and gw.muted == []
    # в топике исходного чата - сводка, в топике соседнего - уведомление
    summary = [m["text"] for m in gw.topic_messages if "ограничен в:" in m["text"]]
    notice = [m for m in gw.topic_messages if m["topic_id"] == 8]
    assert summary and "Соседний" in summary[0]
    assert notice and "Исходный" in notice[0]["text"]


async def test_captcha_command_toggles_flag(storage, gw, admin):
    storage.add_chat(-100, topic_id=7, title="Чат")
    await admin.captcha(chat_id=-100, on=True)
    assert storage.get_chat(-100).captcha is True
    assert "включена" in gw.topic_messages[-1]["text"].lower()
    await admin.captcha(chat_id=-100, on=False)
    assert storage.get_chat(-100).captcha is False


# --- US-001: права бота в защищаемом чате -----------------------------------


async def test_addchat_refuses_chat_where_bot_lacks_rights(storage, gw, admin):
    # Подключить чат, где бот не может ни удалять, ни банить, значит завести
    # тихий отказ: в /chats он числится, а на деле бот бессилен.
    storage.add_pending_chat(-500, "Чат без прав")
    gw.bot_rights_missing[-500] = ["удаление сообщений", "бан участников"]

    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)

    assert gw.created_topics == []
    assert storage.get_chat(-500) is None
    assert storage.list_pending_chats() == [(-500, "Чат без прав")]  # ждет прав
    text = gw.topic_messages[-1]["text"]
    assert "Чат без прав" in text
    assert "удаление сообщений" in text and "бан участников" in text


async def test_addchat_connects_when_rights_check_unavailable(storage, gw, admin):
    # Telegram не ответил на проверку прав - подключаем, но честно говорим, что
    # права не проверены: временный сбой API не должен блокировать привязку.
    storage.add_pending_chat(-501, "Чат")
    gw.bot_rights_missing[-501] = None

    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)

    assert storage.get_chat(-501) is not None
    assert "не удалось проверить" in gw.topic_messages[-1]["text"].lower()


async def test_addchat_connects_chat_with_rights_and_skips_broken_one(storage, gw, admin):
    # Один чат в порядке, второй без прав: первый подключается, второй ждет.
    storage.add_pending_chat(-502, "Хороший")
    storage.add_pending_chat(-503, "Плохой")
    gw.bot_rights_missing[-503] = ["права администратора"]

    await admin.addchat(issuer_id=OWNER, reply_topic=GENERAL)

    assert gw.created_topics == ["Хороший"]
    assert storage.get_chat(-502) is not None
    assert storage.get_chat(-503) is None
    assert storage.list_pending_chats() == [(-503, "Плохой")]


async def test_spam_bans_even_if_original_message_already_gone(storage):
    # US-008: "удаляет исходное сообщение, если оно еще существует" - удаление
    # могло не пройти (сообщение уже стерли), но бан выполняется все равно.
    from spamogon.models import UserStatus

    gw = FakeGateway(delete_ok=False)
    adm = Admin(storage, gw, CFG)
    storage.add_chat(-100, topic_id=7, title="Чат")

    await adm.spam(chat_id=-100, user_id=555, admin_name="Петя", message_id=42)

    assert gw.deleted == [(-100, 42)]  # попытка была
    assert gw.banned == [(-100, 555)]  # и бан состоялся
    assert storage.get_or_create_user(-100, 555).status is UserStatus.BANNED

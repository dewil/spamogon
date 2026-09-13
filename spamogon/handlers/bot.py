"""Сборка aiogram-роутеров и нормализация апдейтов.

Тонкий переходник: превращает Telegram-апдейты в вызовы протестированной
бизнес-логики (pipeline, admin, participant). Сетевого кода здесь минимум,
вся логика решений - в тестируемых модулях.
"""

from __future__ import annotations

import dataclasses
import logging

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, ChatMemberUpdated, Message

from .. import reports
from ..admin import Admin
from ..config import Config
from ..captcha import pass_captcha
from ..quarantine import vouch
from ..detection.hardfilter import hard_hit
from ..models import IncomingMessage, UserStatus
from ..participant import ReportHandler
from ..pipeline import Pipeline
from ..storage import Storage

_MEDIA_ATTRS = ("photo", "video", "document", "animation", "sticker", "voice", "audio", "video_note")
_PRIVILEGED_STATUSES = {"administrator", "creator"}

log = logging.getLogger("spamogon.handlers")


def to_incoming(m: Message) -> IncomingMessage:
    """Нормализовать aiogram Message в доменное IncomingMessage."""
    origin = getattr(m, "forward_origin", None)
    is_fwd_channel = origin is not None and getattr(origin, "type", None) == "channel"
    is_service = bool(
        m.new_chat_members
        or m.left_chat_member
        or m.pinned_message
        or m.new_chat_title
        or m.new_chat_photo
        or m.group_chat_created
        or m.forum_topic_created
        or getattr(m, "forum_topic_edited", None)
        or getattr(m, "forum_topic_closed", None)
        or getattr(m, "forum_topic_reopened", None)
        or getattr(m, "general_forum_topic_hidden", None)
        or getattr(m, "general_forum_topic_unhidden", None)
    )
    has_media = any(getattr(m, attr, None) for attr in _MEDIA_ATTRS)
    # FR-025: reply на корень треда в форум-чате несет forum_topic_created и
    # ответом участнику не является - иначе имя топика поехало бы в контекст
    # как чужая реплика.
    reply = getattr(m, "reply_to_message", None)
    if reply is not None and getattr(reply, "forum_topic_created", None) is not None:
        reply = None
    reply_text = (getattr(reply, "text", None) or getattr(reply, "caption", None) or "") if reply else ""
    u = m.from_user
    return IncomingMessage(
        chat_id=m.chat.id,
        user_id=u.id if u else 0,
        message_id=m.message_id,
        text=m.text or m.caption or "",
        has_media=has_media,
        is_forward_from_channel=is_fwd_channel,
        is_service=is_service,
        author_name=u.full_name if u else "",
        author_username=u.username if u else None,
        is_bot=bool(u.is_bot) if u else False,
        media_group_id=getattr(m, "media_group_id", None),
        is_reply=reply is not None,
        reply_to_text=reply_text or None,
    )


def _harvest_topic_name(message: Message, storage: Storage) -> None:
    """Собрать имя топика из служебных сообщений и reply на корень треда.

    Bot API не отдаёт имя топика по id, поэтому кэшируем из того, что видим:
    forum_topic_created (создание), forum_topic_edited (переименование - имя
    обновится само), forum_topic_created внутри reply_to_message (обычное
    сообщение в топике, где reply указывает на корень треда).
    """
    thread_id = getattr(message, "message_thread_id", None)
    if not thread_id or not getattr(message, "is_topic_message", None):
        return
    created = getattr(message, "forum_topic_created", None)
    if created is not None and getattr(created, "name", None):
        storage.set_topic_name(message.chat.id, thread_id, created.name)
        return
    edited = getattr(message, "forum_topic_edited", None)
    if edited is not None and getattr(edited, "name", None):
        storage.set_topic_name(message.chat.id, thread_id, edited.name)
        return
    # codex-HIGH: forum_topic_created в reply на корень несёт ИСХОДНОЕ имя
    # топика - поздний reply откатил бы rename. Поэтому seed-if-absent:
    # авторитетны только created/edited, reply лишь заполняет пустоту.
    if storage.get_topic_name(message.chat.id, thread_id) is not None:
        return
    reply = getattr(message, "reply_to_message", None)
    root = getattr(reply, "forum_topic_created", None) if reply is not None else None
    if root is not None and getattr(root, "name", None):
        storage.set_topic_name(message.chat.id, thread_id, root.name)


def _incoming_with_topic(message: Message, storage: Storage) -> IncomingMessage:
    """to_incoming + имя топика из кэша (для LLM-контекста)."""
    incoming = to_incoming(message)
    thread_id = getattr(message, "message_thread_id", None)
    if thread_id and getattr(message, "is_topic_message", None):
        name = storage.get_topic_name(message.chat.id, thread_id)
        if name:
            incoming = dataclasses.replace(incoming, topic_name=name)
    return incoming


async def process_message(
    message: Message,
    *,
    bot: Bot,
    storage: Storage,
    pipeline: Pipeline,
    config: Config,
    is_edit: bool = False,
) -> None:
    """Проверка сообщения новичка в защищаемом чате (общий путь message/edit).

    Выделено из хендлера, чтобы тестировать логику переходника без aiogram.
    В защищаемом чате команд бота нет (они в админ-чате), поэтому сообщения на
    `/` тоже проходят лесенку (A-001). Edit перепроверяется, но не инкрементит
    счетчик новичка (A-004).
    """
    # Харвест имен топиков - только для привязанных чатов (codex: иначе таблица
    # копит имена из чатов, где бот сидит без /addchat).
    chat_registered = storage.get_chat(message.chat.id) is not None
    if chat_registered:
        _harvest_topic_name(message, storage)
    # FR-028/029: событие относится к вошедшим, даже если добавивший анонимен.
    # Сначала проверки, затем уборка носителя события.
    if chat_registered and (message.new_chat_members or message.left_chat_member):
        # Сверка раунда 3: если хоть часть обработки сорвалась, носитель события
        # не убираем - след входа в ленте полезнее чистоты, когда неизвестно,
        # проверили ли вошедшего.
        incomplete = False
        for u in message.new_chat_members or []:
            try:
                # FR-028, сверка раунда 2: свой id защищаем независимо от
                # прав, а неизвестный статус не дает разрешения на автобан.
                if u.id == bot.id:
                    continue
                if await _privilege_status(bot, message.chat.id, u.id, config) is not False:
                    continue
                hit = await pipeline.check_join(message.chat.id, u.id, is_bot=u.is_bot)
                if not hit and not u.is_bot:
                    await pipeline.challenge_captcha(message.chat.id, u.id, u.full_name)
            except Exception:  # noqa: BLE001
                # FR-028/029: сбой одного участника не должен терять всю
                # пачку входа и алерт о боте.
                incomplete = True
                log.exception("сбой проверки входа (chat=%s, user=%s)", message.chat.id, u.id)
        added_bots = [u for u in (message.new_chat_members or []) if u.is_bot]
        if added_bots:
            # FR-016/028: алерт нужен и после бана бота, и при добавлении
            # админом - сам факт доступа бота к переписке важен владельцу.
            adder = message.from_user
            adder_is_admin = message.sender_chat is not None or (
                adder is not None
                and await _is_privileged(bot, message.chat.id, adder.id, config)
            )
            try:
                await pipeline.alert_bot_added(
                    message.chat.id,
                    adder.full_name if adder else "неизвестен",
                    adder.id if adder else 0,
                    added_bots,
                    adder_is_admin=adder_is_admin,
                )
            except Exception:  # noqa: BLE001
                # Сбой алерта не должен уносить с собой уборку и остальную ветку.
                incomplete = True
                log.exception("сбой алерта о боте (chat=%s)", message.chat.id)
        if incomplete:
            log.warning("уборка сервисного сообщения пропущена: обработка входа "
                        "неполна (chat=%s)", message.chat.id)
        else:
            await pipeline.cleanup_service_message(message.chat.id, message.message_id)
        return
    # A-002: посты с sender_chat (анонимный админ, привязанный канал) и сообщения
    # без from_user не проверяются. Этот скип - ПЕРВЫМ, до бот-ветки (FR-015):
    # иначе снятие is_bot-скипа зацепило бы @GroupAnonymousBot. Диагностический
    # лог остается - ловит появление sender_chat-вектора в привязанных чатах.
    if message.sender_chat is not None or message.from_user is None:
        if chat_registered:
            sc = message.sender_chat
            log.info(
                "protected skip chat=%s from_user=%s is_bot=%s sender_chat=%s title=%r",
                message.chat.id,
                getattr(message.from_user, "id", None),
                getattr(message.from_user, "is_bot", None),
                getattr(sc, "id", None),
                getattr(sc, "title", None),
            )
        return
    incoming = _incoming_with_topic(message, storage)
    if is_edit:
        # A-003: пометка едет в отчет - иначе перепроверка правки выглядит
        # вторым отчетом на "новое" сообщение (спутано в проде 2026-07-30).
        incoming = dataclasses.replace(incoming, is_edit=True)
    if incoming.is_service:
        # codex: сервисные (created/edited/closed/...) не должны создавать
        # user-запись и дергать сетевой get_chat_member - ранний выход.
        return
    user = storage.get_or_create_user(message.chat.id, message.from_user.id)
    # R6: username для резолва @name. Пишем ТОЛЬКО при изменении (codex: иначе
    # write-транзакция SQLite на каждое сообщение), снос ника чистит маппинг
    # (codex-HIGH: иначе /ban @name бил бы по прежнему владельцу).
    uname = message.from_user.username
    if uname != user.username:
        if uname:
            storage.remember_username(message.chat.id, message.from_user.id, uname)
        else:
            storage.clear_username(message.chat.id, message.from_user.id)
    if user.status.value == "approved":
        # Этап-2: старожил не выпадает из детекции навсегда - каждое его
        # сообщение идёт через дешёвый hard-фильтр (алерт с кнопками, не бан).
        if hard_hit(incoming.text) is None:
            return  # дешёвый пре-чек ДО сетевого get_chat_member
        is_priv = await _is_privileged(bot, message.chat.id, message.from_user.id, config)
        await pipeline.handle_veteran(incoming, is_privileged=is_priv)
        return
    if user.status.value != "newcomer":
        return  # banned - лесенка все равно пропустит
    is_priv = await _is_privileged(bot, message.chat.id, message.from_user.id, config)
    await pipeline.handle(incoming, is_privileged=is_priv, count_clean=not is_edit)


async def _is_privileged(bot: Bot, chat_id: int, user_id: int, config: Config) -> bool:
    """Владелец или админ защищаемого чата -> не проверяется (FR-002 п.1)."""
    # Для сообщений сохраняем лесенку при сбое Telegram; на входе цена
    # ошибки выше, поэтому там используется трехзначный статус напрямую.
    return await _privilege_status(bot, chat_id, user_id, config) is True


async def _privilege_status(bot: Bot, chat_id: int, user_id: int, config: Config) -> bool | None:
    """None означает, что Telegram не позволил установить привилегии."""
    if user_id == config.owner_id:
        return True
    try:
        member = await bot.get_chat_member(chat_id, user_id)
    except Exception as exc:
        log.warning("неизвестны права участника (chat=%s, user=%s): %s", chat_id, user_id, exc)
        return None
    return member.status in _PRIVILEGED_STATUSES


def _resolve_target(
    message: Message,
    command: CommandObject | None,
    storage: Storage | None = None,
    chat_id: int | None = None,
) -> int | None:
    """user_id цели по reply (форвард/автор), числовому аргументу или @username.

    R6: Bot API не резолвит @username -> id, но бот запоминает username из
    сообщений (users.username); @name резолвится по БД защищаемого чата.
    """
    reply = message.reply_to_message
    if reply is not None:
        origin = getattr(reply, "forward_origin", None)
        if origin is not None:
            # Форвард: цель - оригинальный отправитель. Если он скрыт (privacy)
            # или это канал - вернуть None, НЕ форвардера (C-001): иначе /ban на
            # скрытый форвард банит переславшего его админа.
            sender = getattr(origin, "sender_user", None)
            return sender.id if sender is not None else None
        if reply.forward_from is not None:
            return reply.forward_from.id
        if reply.from_user is not None:
            return reply.from_user.id
    if command is not None and command.args:
        arg = command.args.strip().split()[0]
        if arg.lstrip("-").isdigit():
            return int(arg)
        if arg.startswith("@") and len(arg) > 1 and storage is not None and chat_id is not None:
            return storage.lookup_username(chat_id, arg[1:])
    return None


def _resolve_source_message_id(reply: Message | None, target_chat_id: int) -> int | None:
    """message_id исходного сообщения в защищаемом чате для удаления (C-005).

    Команды выполняются в админ-чате, а удалять надо в защищаемом чате, где
    message_id - своя нумерация. Достоверно исходный id известен только из
    channel-форварда того же чата (forward_origin.chat.id совпадает). Для
    форварда от пользователя id недоступен - возвращаем None, чтобы не удалить
    по совпадению чужое сообщение в защищаемом чате.
    """
    if reply is None:
        return None
    origin = getattr(reply, "forward_origin", None)
    if origin is None:
        return None
    chat = getattr(origin, "chat", None)
    message_id = getattr(origin, "message_id", None)
    if chat is not None and message_id is not None and getattr(chat, "id", None) == target_chat_id:
        return message_id
    return None


def _is_user_forward(reply: Message | None) -> bool:
    """Reply - это форвард сообщения ОТ ПОЛЬЗОВАТЕЛЯ (не канала/не скрытого)?

    У такого форварда есть отправитель-пользователь, но нет id исходного
    сообщения в защищаемом чате - удалить оригинал по нему нельзя (C-005).
    """
    if reply is None:
        return False
    origin = getattr(reply, "forward_origin", None)
    if origin is not None and getattr(origin, "sender_user", None) is not None:
        return True
    return getattr(reply, "forward_from", None) is not None


def _manual_delete_source(
    reply: Message | None, target: int | None, target_chat_id: int
) -> tuple[int | None, str | None]:
    """Определить id исходного сообщения для удаления + подсказку админу (C-005).

    Возвращает (source_message_id, hint). Если цель бана резолвится из форварда
    пользователя, но id исходного сообщения недоступен, вместо молчаливого недо-
    бана (юзер забанен, спам-сообщение осталось) возвращаем hint - честную
    подсказку админу удалить сообщение вручную.
    """
    source_mid = _resolve_source_message_id(reply, target_chat_id)
    if source_mid is None and target is not None and _is_user_forward(reply):
        # C5: подсказка формируется ДО ban_member и до подтверждения бана - при
        # flood/forbidden бан не состоится, поэтому НЕ утверждаем «забанен».
        # Сообщаем только факт, известный здесь: id исходного сообщения недоступен.
        hint = (
            f"⚠️ id={target}: не удалось приложить id исходного сообщения (форвард от "
            "пользователя его не содержит). Удалите сообщение в чате вручную."
        )
        return None, hint
    return source_mid, None


def build_dispatcher(
    *,
    bot: Bot,
    storage: Storage,
    gateway,
    config: Config,
    pipeline: Pipeline,
    admin: Admin,
    reporter: ReportHandler,
) -> Dispatcher:
    dp = Dispatcher()
    admin_router = Router()
    protected_router = Router()

    admin_router.message.filter(F.chat.id == config.admin_chat_id)
    # Все, что не админ-чат, идет в protected_router (защищаемые чаты).
    protected_router.message.filter(F.chat.id != config.admin_chat_id)
    protected_router.edited_message.filter(F.chat.id != config.admin_chat_id)

    _register_admin(admin_router, storage, admin, gateway, config)
    _register_protected(protected_router, bot, storage, pipeline, reporter, config)
    _register_callbacks(dp, admin, storage, gateway)
    _register_membership(dp, storage, config)

    dp.include_router(admin_router)
    dp.include_router(protected_router)
    return dp


def _register_membership(dp: Dispatcher, storage: Storage, config: Config) -> None:
    @dp.my_chat_member()
    async def on_my_status(update: ChatMemberUpdated):
        chat = update.chat
        if chat.id == config.admin_chat_id or chat.type not in ("group", "supergroup"):
            return
        status = update.new_chat_member.status
        if status in ("administrator", "member"):
            storage.add_pending_chat(chat.id, chat.title or str(chat.id))
        elif status in ("left", "kicked"):
            storage.remove_pending_chat(chat.id)


def _register_callbacks(dp: Dispatcher, admin: Admin, storage: Storage, gateway) -> None:
    @dp.callback_query()
    async def on_callback(cb: CallbackQuery):
        parsed = reports.parse_cb(cb.data or "")
        if parsed is None:
            await cb.answer()
            return
        who = cb.from_user.full_name
        if parsed[0] in ("hban", "hmut"):
            # hard-алерт: бан или мут + удаление рекламного сообщения (message_id в cb).
            _, h_chat_id, h_user_id, h_message_id = parsed
            if parsed[0] == "hban":
                await admin.report_ban(h_chat_id, h_user_id, who, message_id=h_message_id)
            else:
                await admin.mute_from_alert(h_chat_id, h_user_id, who, message_id=h_message_id)
            await cb.answer("Готово")
            return
        action, chat_id, user_id = parsed
        if action == "vch":
            # user_id здесь - message_id сообщения под карантином (см. vouch_cb).
            message_id = user_id
            voucher = storage.get_or_create_user(chat_id, cb.from_user.id)
            if voucher.status == UserStatus.NEWCOMER:
                # Новичок за новичка не ручается: иначе спамер приводит второй
                # аккаунт и спасает себя им.
                await cb.answer("Ручаться за сообщения могут только участники чата")
                return
            ok = await vouch(storage, gateway, chat_id, message_id,
                             voucher_id=cb.from_user.id)
            await cb.answer("Спасибо, сообщение оставлено" if ok
                            else "Нельзя: это ваше сообщение либо окно уже закрыто")
            return
        if action == "cap":
            # Капчу проходит только тот, кому она выдана: чужое нажатие - отказ.
            if cb.from_user.id != user_id:
                await cb.answer("Это не ваша кнопка")
                return
            ok = await pass_captcha(storage, gateway, chat_id, user_id)
            await cb.answer("Спасибо, добро пожаловать!" if ok else "Капча уже неактуальна")
            return
        if action == "unmute":
            await admin.unmute_button(chat_id, user_id, who)
            await cb.answer("Готово")
            return
        if action == "unban":
            await admin.unban_button(chat_id, user_id, who)
        elif action == "rban":
            await admin.report_ban(chat_id, user_id, who)
        elif action == "rign":
            await admin.report_ignore(chat_id, user_id, who)
        await cb.answer("Готово")


def _register_protected(
    router: Router,
    bot: Bot,
    storage: Storage,
    pipeline: Pipeline,
    reporter: ReportHandler,
    config: Config,
) -> None:
    @router.message(Command("report"))
    async def on_report(message: Message, command: CommandObject):
        reply = message.reply_to_message
        try:
            if reply is None or reply.from_user is None:
                # C-002: bare /report тоже под rate-limit (не в обход через delete).
                if message.from_user is not None:
                    await reporter.report_no_target(
                        message.chat.id, message.from_user.id, message.message_id
                    )
                return
            reported = to_incoming(reply)

            async def resolve_priv():
                return await _is_privileged(bot, message.chat.id, reply.from_user.id, config)

            await reporter.report(
                reported,
                reporter_id=message.from_user.id,
                reporter_name=message.from_user.full_name,
                report_message_id=message.message_id,
                resolve_target_privileged=resolve_priv,
            )
        except Exception:
            pass

    @router.message()
    async def on_message(message: Message):
        await process_message(
            message, bot=bot, storage=storage, pipeline=pipeline, config=config, is_edit=False
        )

    @router.edited_message()
    async def on_edited(message: Message):
        await process_message(
            message, bot=bot, storage=storage, pipeline=pipeline, config=config, is_edit=True
        )


def _register_admin(router: Router, storage: Storage, admin: Admin, gateway, config: Config) -> None:
    def chat_for_topic(message: Message):
        return storage.get_chat_by_topic(message.message_thread_id)

    @router.message(Command("help", "start"))
    async def cmd_help(message: Message):
        await admin.help(message.message_thread_id)

    @router.message(Command("addchat"))
    async def cmd_addchat(message: Message):
        await admin.addchat(message.from_user.id, message.message_thread_id)

    @router.message(Command("chats"))
    async def cmd_chats(message: Message):
        await admin.list_chats(message.message_thread_id)

    @router.message(Command("delchat"))
    async def cmd_delchat(message: Message, command: CommandObject):
        target = None
        if command.args and command.args.strip().lstrip("-").isdigit():
            target = int(command.args.strip())
        if target is None:
            await gateway.send_topic_message(
                message.message_thread_id, "Использование: /delchat <chat_id>"
            )
            return
        await admin.delchat(message.from_user.id, target, message.message_thread_id)

    @router.message(Command("watch"))
    async def cmd_watch(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        arg = (command.args or "").strip().lower()
        if arg not in ("on", "off"):
            await gateway.send_topic_message(chat.topic_id, "Использование: /watch on|off")
            return
        await admin.watch(chat.chat_id, arg == "on")

    @router.message(Command("cleanup"))
    async def cmd_cleanup(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        await admin.cleanup(chat.chat_id, chat.topic_id, (command.args or "").strip().lower())

    @router.message(Command("captcha"))
    async def on_captcha(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        arg = (command.args or "").strip().lower()
        if arg not in ("on", "off"):
            await gateway.send_topic_message(chat.topic_id, "Использование: /captcha on|off")
            return
        await admin.captcha(chat.chat_id, on=(arg == "on"))

    @router.message(Command("action"))
    async def cmd_action(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        arg = (command.args or "").strip().lower()
        if arg not in ("ban", "mute", "quarantine"):
            await gateway.send_topic_message(
                chat.topic_id, "Использование: /action ban|mute|quarantine")
            return
        await admin.action(chat.chat_id, arg)

    @router.message(Command("setprompt"))
    async def cmd_setprompt(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        await admin.set_prompt(chat.chat_id, command.args or "")

    @router.message(Command("prompt"))
    async def cmd_prompt(message: Message):
        chat = chat_for_topic(message)
        if chat is None:
            return
        await admin.show_prompt(chat.chat_id)

    @router.message(Command("stopwords"))
    async def cmd_stopwords(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        parts = (command.args or "").strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else ""
        phrase = parts[1] if len(parts) > 1 else ""
        await admin.stopwords(chat.chat_id, sub, phrase)

    @router.message(Command("ban"))
    async def cmd_ban(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        target = _resolve_target(message, command, storage=storage, chat_id=chat.chat_id)
        if target is None:
            await gateway.send_topic_message(
                chat.topic_id, "Укажите user_id или ответьте на форвард сообщения."
            )
            return
        source_mid, hint = _manual_delete_source(message.reply_to_message, target, chat.chat_id)
        if hint:
            await gateway.send_topic_message(chat.topic_id, hint)
        await admin.ban(chat.chat_id, target, message.from_user.full_name, message_id=source_mid)

    @router.message(Command("spam"))
    async def cmd_spam(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        target = _resolve_target(message, command, storage=storage, chat_id=chat.chat_id)
        if target is None:
            await gateway.send_topic_message(
                chat.topic_id, "Ответьте /spam на форвард пропущенного спама."
            )
            return
        source_mid, hint = _manual_delete_source(message.reply_to_message, target, chat.chat_id)
        if hint:
            await gateway.send_topic_message(chat.topic_id, hint)
        await admin.spam(chat.chat_id, target, message.from_user.full_name, message_id=source_mid)

    @router.message(Command("unmute"))
    async def cmd_unmute(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        target = _resolve_target(message, command, storage=storage, chat_id=chat.chat_id)
        if target is None:
            await gateway.send_topic_message(chat.topic_id, "Использование: /unmute <user_id>")
            return
        await admin.unmute(chat.chat_id, target, message.from_user.full_name)

    @router.message(Command("unban"))
    async def cmd_unban(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        target = _resolve_target(message, command, storage=storage, chat_id=chat.chat_id)
        if target is None:
            await gateway.send_topic_message(chat.topic_id, "Использование: /unban <user_id>")
            return
        await admin.unban(chat.chat_id, target, message.from_user.full_name)

    @router.message(Command("approve"))
    async def cmd_approve(message: Message, command: CommandObject):
        chat = chat_for_topic(message)
        if chat is None:
            return
        target = _resolve_target(message, command, storage=storage, chat_id=chat.chat_id)
        if target is None:
            await gateway.send_topic_message(chat.topic_id, "Использование: /approve <user_id>")
            return
        await admin.approve(chat.chat_id, target)

    @router.message(Command("stats"))
    async def cmd_stats(message: Message):
        chat = chat_for_topic(message)
        if chat is None:
            return
        await admin.stats(chat.chat_id)

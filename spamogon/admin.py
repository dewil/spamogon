"""Бизнес-логика админ-команд (топики форум-чата) - без aiogram, тестируема.

Команды в топике чата резолвят целевой чат по topic_id; /addchat и /chats -
из топика "General". Права (участник админ-чата, владелец для /addchat,
/delchat) частично проверяются здесь (владелец), частично на слое хендлеров
(scope админ-чата). Действия выполняются через gateway; ответы уходят тем же
gateway в топик, откуда пришла команда (хендлеры - тонкий переходник).
"""

from __future__ import annotations

from . import reports
from .crosschat import propagate_ban
from .config import Config
from .gateway import BanOutcome, TelegramGateway
from .models import UserStatus
from .storage import Storage

HELP_TEXT = (
    "Спамогон - анти-спам бот для нескольких чатов. Проверяет только новичков "
    "лесенкой: бан-листы CAS и lols -> стоп-слова и эвристики -> LLM. Найденный спам "
    "удаляет и банит автора, отчёт с кнопкой разбана шлёт в топик чата. Каждый "
    "подключённый чат - отдельный топик здесь, в админ-чате.\n"
    "\n"
    "Новый чат подключается в РЕЖИМЕ ОБУЧЕНИЯ (только отчёты, без банов), пока "
    "бот не узнает завсегдатаев. Когда обкатал - переводи в боевой: /watch off.\n"
    "\n"
    "Старожилы тоже под присмотром: hard-фильтр (казино, ставки и т.п.) на "
    "каждое сообщение; хит - алерт с кнопками Забанить/Мут/Игнор, сам бот "
    "старожилов не трогает.\n"
    "\n"
    "В топике General:\n"
    "/addchat - подключить чаты, куда добавлен бот (владелец)\n"
    "/chats - список чатов и их режим (обучение/боевой)\n"
    "/delchat <id> - отключить чат (владелец)\n"
    "/help - эта справка\n"
    "\n"
    "В топике конкретного чата:\n"
    "/watch on|off - обучение / боевой режим\n"
    "/action ban|mute|quarantine - что делать со спамом новичка\n"
    "/captcha on|off - капча на входе: кнопка \"Подтвердить\", иначе кик\n"
    "/cleanup on|off - убирать сообщения о входе и выходе\n"
    "/stats - статистика по чату\n"
    "/setprompt <текст> - доп. инструкция LLM для этого чата\n"
    "/prompt - показать текущий промпт\n"
    "/stopwords add|del|list <фраза> - стоп-слова чата\n"
    "/approve <id> - пометить пользователя как своего\n"
    "/ban [id] | /spam [id] - забанить (ответом на форвард спама или по id)\n"
    "/unban <id> - разбанить\n"
    "/unmute <id> - размутить\n"
    "\n"
    "В защищаемом чате:\n"
    "/report (ответом на спам) - пожаловаться боту на пропущенное сообщение\n"
    "\n"
    "Подробное руководство по каждой команде (права, ошибки, взаимодействие "
    "режимов): docs/commands.md в репозитории бота."
)


class Admin:
    def __init__(self, storage: Storage, gateway: TelegramGateway, config: Config):
        self._storage = storage
        self._gw = gateway
        self._config = config

    def _is_owner(self, user_id: int) -> bool:
        return user_id == self._config.owner_id

    # --- /help: возможности и команды ------------------------------------

    async def help(self, topic_id: int | None) -> None:
        """Рассказать о возможностях бота и командах (в топик, откуда вызвана)."""
        await self._gw.send_topic_message(topic_id, HELP_TEXT)

    # --- US-001: привязка чатов ------------------------------------------

    async def addchat(self, issuer_id: int, reply_topic: int) -> None:
        """Привязать все чаты, куда бота добавили (FR-006). Только владелец."""
        if not self._is_owner(issuer_id):
            await self._gw.send_topic_message(
                reply_topic, "Команда /addchat доступна только владельцу."
            )
            return
        pending = self._storage.list_pending_chats()
        if not pending:
            await self._gw.send_topic_message(
                reply_topic,
                "Нет новых чатов для привязки. Добавьте бота админом в чат и повторите.",
            )
            return
        registered: list[str] = []
        blocked: list[str] = []
        unchecked: list[str] = []
        for chat_id, title in pending:
            existing = self._storage.get_chat(chat_id)
            if existing is not None:
                self._storage.remove_pending_chat(chat_id)
                registered.append(f"«{title}» (id={chat_id})")
                continue
            # US-001: без прав бот в чате бессилен, а в /chats выглядел бы
            # подключенным - тихий отказ. Не подключаем, чат ждет в pending.
            missing = await self._gw.missing_bot_rights(chat_id)
            if missing:
                blocked.append(f"«{title}» (id={chat_id}): нет прав - {', '.join(missing)}")
                continue
            if missing is None:
                unchecked.append(f"«{title}» (id={chat_id})")
            # C-004: атомарно забираем pending до create_topic - иначе два
            # конкурентных /addchat создали бы два топика и orphan.
            if not self._storage.claim_pending_chat(chat_id):
                continue
            topic_id = await self._gw.create_topic(title)
            # Новый чат - в обучении (watch): бот ещё не знает участников, боевой
            # режим рискует забанить старожила. Оператор снимет через /watch off.
            self._storage.add_chat(chat_id, topic_id, title, watch_default=True)
            registered.append(f"«{title}» (id={chat_id})")
        if not registered and not blocked:
            return
        parts: list[str] = []
        if registered:
            parts.append(
                "Подключены чаты (режим обучения, баны выключены - /watch off для "
                "боевого):\n" + "\n".join("• " + r for r in registered)
            )
        if unchecked:
            parts.append(
                "Права бота не удалось проверить (Telegram не ответил), чат подключен "
                "как есть:\n" + "\n".join("• " + r for r in unchecked)
            )
        if blocked:
            parts.append(
                "Не подключены - выдайте боту права администратора в чате и повторите "
                "/addchat:\n" + "\n".join("• " + r for r in blocked)
            )
        await self._gw.send_topic_message(reply_topic, "\n\n".join(parts))

    async def list_chats(self, reply_topic: int) -> None:
        """Список подключенных чатов с режимами active/watch (US-001, /chats)."""
        chats = self._storage.list_chats()
        if not chats:
            await self._gw.send_topic_message(reply_topic, "Нет подключенных чатов.")
            return
        lines = ["Подключенные чаты:"]
        for c in chats:
            # В watch-режиме action не применяется (pipeline банит/мутит только
            # вне watch), поэтому "действие" показываем лишь для боевых чатов -
            # иначе "действие: ban" врёт, что в watch-чате банят.
            if c.watch:
                lines.append(f"• «{c.title}» (id={c.chat_id}) - watch (только отчеты, банов нет)")
            else:
                lines.append(f"• «{c.title}» (id={c.chat_id}) - боевой, действие: {c.action}")
        await self._gw.send_topic_message(reply_topic, "\n".join(lines))

    async def delchat(self, issuer_id: int, chat_id: int, reply_topic: int) -> None:
        """Отвязать чат (FR-006, /delchat). Только владелец."""
        if not self._is_owner(issuer_id):
            await self._gw.send_topic_message(
                reply_topic, "Команда /delchat доступна только владельцу."
            )
            return
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            await self._gw.send_topic_message(reply_topic, f"Чат id={chat_id} не подключен.")
            return
        self._storage.delete_chat(chat_id)
        # C-004: бот остаётся в чате, нового my_chat_member не будет - возвращаем
        # чат в pending, чтобы его можно было заново привязать /addchat.
        self._storage.add_pending_chat(chat_id, chat.title)
        await self._gw.send_topic_message(reply_topic, f"Чат id={chat_id} отвязан.")

    # --- US-002: watch-режим ---------------------------------------------

    async def watch(self, chat_id: int, on: bool) -> None:
        """Переключить watch-режим чата (US-002). Ответ в топик чата."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        self._storage.set_watch(chat_id, on)
        state = "watch (только отчеты, без банов)" if on else "боевой (баны включены)"
        await self._gw.send_topic_message(chat.topic_id, f"Режим чата: {state}.")

    # --- US-005: разбан (кнопка под отчетом и /unban) --------------------

    async def _do_unban(self, chat_id: int, user_id: int, topic_id: int, admin_name: str) -> None:
        """Снять бан + approve + учесть как ложное срабатывание (FR-007, US-005).

        B-005: если Telegram-разбан не удался (нет прав), НЕ меняем БД и честно
        сообщаем об ошибке - иначе SQLite -> approved, а в чате юзер всё ещё в бане.
        """
        ok = await self._gw.unban_member(chat_id, user_id)
        if not ok:
            await self._gw.send_topic_message(
                topic_id, f"Не удалось разбанить {user_id}: у бота нет прав в чате."
            )
            return
        self._storage.approve_user(chat_id, user_id)
        self._storage.log_event(chat_id, user_id, kind="unban")
        await self._gw.send_topic_message(topic_id, reports.unban_note(admin_name))

    async def unban_button(self, chat_id: int, user_id: int, admin_name: str) -> None:
        """Обработка инлайн-кнопки «Разбанить» под отчетом о бане (US-005)."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_unban(chat_id, user_id, chat.topic_id, admin_name)

    async def action(self, chat_id: int, mode: str) -> None:
        """Действие на спам новичка (/action ban|mute): auto-mute вместо бана."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        self._storage.set_action(chat_id, mode)
        label = {
            "mute": "mute (мут вместо бана, эскалация кнопкой)",
            "quarantine": ("quarantine (кнопка «Это не спам» на 10 секунд; никто не "
                           "вступился - сообщение удаляется, автор остается в чате)"),
        }.get(mode, "ban (бан)")
        await self._gw.send_topic_message(
            chat.topic_id, f"Действие на спам новичков: {label}."
        )

    # --- US-006: per-chat LLM-промпт -------------------------------------

    async def set_prompt(self, chat_id: int, text: str) -> None:
        """Задать LLM-контекст чата (US-006); применяется со следующей проверки."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        text = text.strip()
        if not text:
            await self._gw.send_topic_message(chat.topic_id, "Использование: /setprompt <текст>")
            return
        self._storage.set_prompt(chat_id, text)
        await self._gw.send_topic_message(chat.topic_id, "Промпт чата обновлен.")

    async def show_prompt(self, chat_id: int) -> None:
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        prompt = chat.llm_prompt or "(не задан, используется базовый)"
        await self._gw.send_topic_message(chat.topic_id, f"Текущий промпт чата:\n{prompt}")

    # --- US-007: стоп-слова ----------------------------------------------

    async def stopwords(self, chat_id: int, sub: str, phrase: str = "") -> None:
        """/stopwords add|del|list <фраза> - управление стоп-словами чата (US-007)."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        topic = chat.topic_id
        phrase = phrase.strip()
        if sub == "list":
            words = self._storage.list_stopwords(chat_id)
            body = "\n".join("• " + w for w in words) if words else "(пусто)"
            await self._gw.send_topic_message(topic, f"Стоп-слова чата:\n{body}")
        elif sub == "add":
            if not phrase:
                await self._gw.send_topic_message(topic, "Использование: /stopwords add <фраза>")
                return
            self._storage.add_stopword(chat_id, phrase)
            await self._gw.send_topic_message(topic, f"Добавлено стоп-слово: «{phrase}».")
        elif sub == "del":
            if not phrase:
                await self._gw.send_topic_message(topic, "Использование: /stopwords del <фраза>")
                return
            self._storage.del_stopword(chat_id, phrase)
            await self._gw.send_topic_message(topic, f"Удалено стоп-слово: «{phrase}».")
        else:
            await self._gw.send_topic_message(topic, "Использование: /stopwords add|del|list <фраза>")

    # --- US-008: ручная модерация ----------------------------------------

    @staticmethod
    def _prior_status_line(status: str | None) -> str | None:
        """FR-017: строка о статусе цели ДО бана - обратная связь модерации.

        Инцидент 2026-07-24: 6 слепых банов за 20с; "уже был забанен" на
        втором сразу показал бы, что первый сработал, а оставшиеся
        сообщения - хвост burst'а, не новый поток.
        """
        if status is None:
            return None
        if status == "kicked":
            return "⚠️ До бана: уже был забанен - предыдущий бан сработал."
        if status == "left":
            return "⚠️ До бана: не был участником чата - возможно, спам идет с другого аккаунта."
        return "До бана: участник."

    async def _do_manual_ban(
        self, chat_id: int, user_id: int, topic_id: int, note: str, message_id: int | None
    ) -> None:
        if message_id:
            await self._gw.delete_message(chat_id, message_id)
        # FR-017: статус берем ДО ban_member (после - всегда kicked).
        prior = await self._gw.get_member_status(chat_id, user_id)
        outcome = await self._gw.ban_member(chat_id, user_id)
        if outcome != BanOutcome.OK:
            reason = (
                "Telegram троттлит (flood), повторите позже"
                if outcome == BanOutcome.FLOOD
                else "у бота нет прав в чате"
            )
            await self._gw.send_topic_message(
                topic_id, f"Не удалось забанить {user_id}: {reason}."
            )
            return
        self._storage.ban_user(chat_id, user_id)
        self._storage.log_event(chat_id, user_id, kind="ban", layer="manual")
        status_line = self._prior_status_line(prior)
        if status_line:
            note = f"{note}\n{status_line}"
        await self._gw.send_topic_message(
            topic_id, note, buttons=[("Разбанить", reports.unban_cb(chat_id, user_id))]
        )
        # FR-022: ручной бан - решение человека, в остальных чатах тоже бан.
        try:
            res = await propagate_ban(self._storage, self._gw, origin_chat_id=chat_id,
                                      user_id=user_id, manual=True)
        except Exception:  # noqa: BLE001
            return
        summary = reports.cross_chat_summary(res.acted, res.notified, res.failed)
        if summary:
            await self._gw.send_topic_message(topic_id, summary)

    async def ban(
        self, chat_id: int, user_id: int, admin_name: str, message_id: int | None = None
    ) -> None:
        """Ручной бан (FR-008 /ban): бан + удаление сообщения, если указано."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_manual_ban(
            chat_id, user_id, chat.topic_id, f"🚫 {admin_name} забанил id={user_id}.", message_id
        )

    async def spam(
        self, chat_id: int, user_id: int, admin_name: str, message_id: int | None = None
    ) -> None:
        """Пропущенный спам (FR-008 /spam): бан автора + удаление исходного сообщения."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_manual_ban(
            chat_id,
            user_id,
            chat.topic_id,
            f"🚫 {admin_name} пометил пропущенный спам и забанил id={user_id}.",
            message_id,
        )

    async def cleanup(self, chat_id: int, topic_id: int, mode: str) -> None:
        """FR-029: уборка включается отдельно для каждого чата."""
        if self._storage.get_chat(chat_id) is None:
            return
        if mode not in ("on", "off"):
            await self._gw.send_topic_message(topic_id, "Использование: /cleanup on|off")
            return
        self._storage.set_cleanup(chat_id, mode == "on")
        state = "включена" if mode == "on" else "выключена"
        await self._gw.send_topic_message(topic_id, f"Уборка сообщений о входе и выходе {state}.")

    async def captcha(self, chat_id: int, on: bool) -> None:
        """FR-023: включить/выключить капчу на входе в этом чате."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        self._storage.set_captcha(chat_id, on)
        state = "включена" if on else "выключена"
        extra = (" Новые участники будут молчать до нажатия кнопки; "
                 "не нажал за 5 мин - кик с правом вернуться.") if on else ""
        await self._gw.send_topic_message(chat.topic_id, f"Капча на входе {state}.{extra}")

    async def unban(self, chat_id: int, user_id: int, admin_name: str) -> None:
        """Ручной разбан (FR-008 /unban): снять бан + approve."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_unban(chat_id, user_id, chat.topic_id, admin_name)

    async def approve(self, chat_id: int, user_id: int) -> None:
        """Одобрить без разбана (FR-008 /approve): больше не проверяется."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        self._storage.approve_user(chat_id, user_id)
        await self._gw.send_topic_message(chat.topic_id, f"Пользователь id={user_id} одобрен.")

    # --- US-009: кнопки под жалобой /report ------------------------------

    async def report_ban(
        self, chat_id: int, user_id: int, admin_name: str, message_id: int | None = None
    ) -> None:
        """Кнопка «Забанить» под жалобой участника (US-009) или hard-алертом.

        message_id (hban, hard-алерт) - id рекламного сообщения: бан удаляет и
        его (codex-находка: раньше кнопка банила, но реклама оставалась в чате).
        """
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_manual_ban(
            chat_id,
            user_id,
            chat.topic_id,
            f"🚫 {admin_name} забанил id={user_id} по жалобе.",
            message_id=message_id,
        )

    async def mute_from_alert(
        self, chat_id: int, user_id: int, admin_name: str, message_id: int | None = None
    ) -> None:
        """Кнопка «Мут» hard-алерта: удалить сообщение + бессрочный мут.

        Мягкая альтернатива бану для старожила: остаётся в чате, но молчит до
        ручного размута. Статус в БД не меняется (approved), факт мута - флаг
        muted; «Размутить» или /unmute возвращают право голоса.
        """
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        user = self._storage.get_or_create_user(chat_id, user_id)
        # codex-HIGH: restrictChatMember ПЕРЕЗАПИСЫВАЕТ banned-rights - мут
        # забаненного снял бы бан. Отказ до любых действий.
        if user.status == UserStatus.BANNED:
            await self._gw.send_topic_message(
                chat.topic_id, f"id={user_id} забанен - мут неприменим."
            )
            return
        # Идемпотентность: второй клик «Мут» (два админа) не плодит события.
        if self._storage.is_muted(chat_id, user_id):
            await self._gw.send_topic_message(chat.topic_id, f"id={user_id} уже в муте.")
            return
        deleted = False
        if message_id:
            deleted = await self._gw.delete_message(chat_id, message_id)
        ok = await self._gw.mute_member(chat_id, user_id)
        if not ok:
            await self._gw.send_topic_message(
                chat.topic_id, f"Не удалось замутить {user_id}: у бота нет прав в чате."
            )
            return
        self._storage.set_muted(chat_id, user_id, True)
        self._storage.log_event(chat_id, user_id, kind="mute")
        sent = await self._gw.send_topic_message(
            chat.topic_id,
            reports.mute_note(admin_name, user_id, deleted=deleted),
            buttons=[("Размутить", reports.unmute_cb(chat_id, user_id))],
        )
        if not sent:
            # codex-HIGH: мут без следа - юзер замучен, а кнопки нигде нет.
            # Fallback-нотис с подсказкой команды восстановления.
            await self._gw.send_notice(
                chat.topic_id,
                f"id={user_id} замучен, но нотис с кнопкой не доставлен - "
                f"/unmute {user_id} в топике чата.",
            )

    async def _do_unmute(
        self, chat_id: int, user_id: int, topic_id: int, admin_name: str
    ) -> None:
        user = self._storage.get_or_create_user(chat_id, user_id)
        # codex-HIGH: stale-кнопка «Размутить» после более позднего бана сняла бы
        # бан (restrict перезаписывает banned-rights) при BANNED в БД - слепая зона.
        if user.status == UserStatus.BANNED:
            await self._gw.send_topic_message(
                topic_id, f"id={user_id} забанен - размут неприменим (см. «Разбанить»)."
            )
            return
        ok = await self._gw.unmute_member(chat_id, user_id)
        if not ok:
            await self._gw.send_topic_message(
                topic_id, f"Не удалось размутить {user_id}: у бота нет прав в чате."
            )
            return
        was_muted = self._storage.is_muted(chat_id, user_id)
        self._storage.set_muted(chat_id, user_id, False)
        if was_muted:
            self._storage.log_event(chat_id, user_id, kind="unmute")
            await self._gw.send_topic_message(topic_id, reports.unmute_note(admin_name))
        else:
            await self._gw.send_topic_message(
                topic_id, f"Ограничения с id={user_id} сняты (в муте не числился)."
            )

    async def unmute_button(self, chat_id: int, user_id: int, admin_name: str) -> None:
        """Кнопка «Размутить» под нотисом о муте."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_unmute(chat_id, user_id, chat.topic_id, admin_name)

    async def unmute(self, chat_id: int, user_id: int, admin_name: str) -> None:
        """Команда /unmute <user_id> - путь восстановления, независимый от кнопки."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._do_unmute(chat_id, user_id, chat.topic_id, admin_name)

    async def report_ignore(self, chat_id: int, user_id: int, admin_name: str) -> None:
        """Кнопка «Игнор» под жалобой участника (US-009)."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        await self._gw.send_topic_message(
            chat.topic_id, f"Жалоба на id={user_id} проигнорирована ({admin_name})."
        )

    # --- US-010: статистика ----------------------------------------------

    async def stats(self, chat_id: int, now: float | None = None) -> None:
        """Сводка по чату за все время и за 7 дней (US-010, FR-009)."""
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        data = self._storage.stats(chat_id, now=now)
        lines = [f"📊 Статистика чата «{chat.title}»"]
        for label, key in (("Всего", "all"), ("За 7 дней", "window")):
            s = data[key]
            lines.append(
                f"{label}: проверено {s['checked']}, "
                f"банов {s['bans']} (CAS {s['bans_cas']} / lols {s['bans_lols']} / LLM {s['bans_llm']}), "
                f"разбанов {s['unbans']}, watch-детектов {s['watch_detects']}, "
                f"hard-алертов {s['hard_alerts']}, мутов {s['mutes']}"
            )
        await self._gw.send_topic_message(chat.topic_id, "\n".join(lines))

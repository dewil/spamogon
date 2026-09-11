"""Боевая реализация TelegramGateway поверх aiogram.Bot.

Тонкий адаптер: переводит вызовы бизнес-логики в Bot API и гасит ошибки прав
в булев результат (бан/удаление) - чтобы pipeline мог сообщить о проблеме
отчетом, а не падать. topic_id - это message_thread_id топика админ-чата;
для "General" он может быть None (шлем без треда).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramRetryAfter
from aiogram.types import ChatPermissions, InlineKeyboardButton, InlineKeyboardMarkup

from .. import reports
from ..gateway import BanOutcome

log = logging.getLogger("spamogon.gateway")

MAX_TOPIC_NAME = 128  # ограничение Bot API на имя топика форума
FLOOD_RETRIES = 2  # сколько раз переждать 429 flood, прежде чем сдаться


class AiogramGateway:
    def __init__(
        self,
        bot: Bot,
        admin_chat_id: int,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        flood_retries: int = FLOOD_RETRIES,
    ):
        self._bot = bot
        self._admin_chat_id = admin_chat_id
        self._sleep = sleep
        self._flood_retries = flood_retries

    async def _do(self, action: Callable[[], Awaitable]) -> bool:
        """Выполнить действие Bot API, отличая flood (429) от потери прав.

        B-004: TelegramRetryAfter (429) - это троттлинг, а не отсутствие прав;
        ждём retry_after и повторяем (ограниченно). Прочие TelegramAPIError
        (нет прав и т.п.) -> False сразу, без ретраев.
        """
        for attempt in range(self._flood_retries + 1):
            try:
                await action()
                return True
            except TelegramRetryAfter as e:
                if attempt >= self._flood_retries:
                    log.warning("Telegram flood: сдаёмся после %d ретраев", attempt)
                    return False
                await self._sleep(e.retry_after)
            except TelegramAPIError as e:
                # C-003/C-004: не роняем хендлер на ошибке прав/удалённом топике/
                # длинном тексте - логируем и возвращаем неуспех.
                log.warning("Telegram API отказал: %s", e)
                return False
        return False

    async def delete_message(self, chat_id: int, message_id: int) -> bool:
        return await self._do(lambda: self._bot.delete_message(chat_id, message_id))

    async def ban_member(self, chat_id: int, user_id: int) -> BanOutcome:
        """Забанить, отличая flood (429) от потери прав (B-004).

        При исчерпании flood-ретраев возвращаем FLOOD (временный отказ, не путать
        с потерей прав): pipeline не снимет намерение и не соврёт «нет прав» -
        reconcile добьёт бан позже. Прочие ошибки Bot API -> FORBIDDEN.
        """
        for attempt in range(self._flood_retries + 1):
            try:
                await self._bot.ban_chat_member(chat_id, user_id)
                return BanOutcome.OK
            except TelegramRetryAfter as e:
                if attempt >= self._flood_retries:
                    log.warning("Telegram flood на бане: сдаёмся после %d ретраев", attempt)
                    return BanOutcome.FLOOD
                await self._sleep(e.retry_after)
            except TelegramAPIError as e:
                log.warning("Telegram отказал в бане: %s", e)
                return BanOutcome.FORBIDDEN
        return BanOutcome.FLOOD

    async def unban_member(self, chat_id: int, user_id: int) -> bool:
        return await self._do(
            lambda: self._bot.unban_chat_member(chat_id, user_id, only_if_banned=True)
        )

    async def mute_member(self, chat_id: int, user_id: int) -> bool:
        # Бессрочный мут: restrictChatMember без until_date и со снятыми правами.
        return await self._do(
            lambda: self._bot.restrict_chat_member(
                chat_id, user_id, permissions=ChatPermissions(can_send_messages=False)
            )
        )

    async def unmute_member(self, chat_id: int, user_id: int) -> bool:
        # Снятие мута: restrictChatMember с выданными правами. Явно перечисляем
        # основные права (Bot API трактует незаданные поля как False).
        return await self._do(
            lambda: self._bot.restrict_chat_member(
                chat_id,
                user_id,
                permissions=ChatPermissions(
                    can_send_messages=True,
                    can_send_audios=True,
                    can_send_documents=True,
                    can_send_photos=True,
                    can_send_videos=True,
                    can_send_video_notes=True,
                    can_send_voice_notes=True,
                    can_send_polls=True,
                    can_send_other_messages=True,
                    can_add_web_page_previews=True,
                    can_invite_users=True,
                    can_change_info=True,
                    can_pin_messages=True,
                    can_manage_topics=True,
                ),
            )
        )

    async def get_member_status(self, chat_id: int, user_id: int) -> str | None:
        """Native-статус участника; None при ошибке (fail-open для вызывающего)."""
        try:
            member = await self._bot.get_chat_member(chat_id, user_id)
        except TelegramAPIError:
            return None
        return member.status

    async def missing_bot_rights(self, chat_id: int) -> list[str] | None:
        """Чего боту не хватает в чате, чтобы модерировать (US-001).

        Пустой список - прав достаточно. None - спросить не удалось: это НЕ то
        же самое, что "прав нет", и решение принимает вызывающий, а не мы за
        него (иначе временный отказ Telegram читался бы как отсутствие прав).
        """
        try:
            me = await self._bot.get_me()
            member = await self._bot.get_chat_member(chat_id, me.id)
        except TelegramAPIError as e:
            log.warning("Не удалось проверить права бота в чате %s: %s", chat_id, e)
            return None
        if getattr(member, "status", None) != "administrator":
            return ["права администратора"]
        missing = []
        if not getattr(member, "can_delete_messages", False):
            missing.append("удаление сообщений")
        if not getattr(member, "can_restrict_members", False):
            missing.append("бан участников")
        return missing

    async def send_report(
        self, topic_id: int, text: str, unban_target: tuple[int, int] | None = None
    ) -> bool:
        buttons = None
        if unban_target is not None:
            cid, uid = unban_target
            buttons = [("Разбанить", reports.unban_cb(cid, uid))]
        return await self.send_topic_message(topic_id, text, buttons)

    async def send_notice(self, topic_id: int, text: str) -> None:
        await self.send_topic_message(topic_id, text)

    async def forward_to_topic(self, topic_id: int, from_chat_id: int, message_id: int) -> bool:
        kwargs: dict = {
            "chat_id": self._admin_chat_id,
            "from_chat_id": from_chat_id,
            "message_id": message_id,
        }
        if topic_id:
            kwargs["message_thread_id"] = topic_id
        return await self._do(lambda: self._bot.forward_message(**kwargs))

    async def create_topic(self, title: str) -> int:
        res = await self._bot.create_forum_topic(
            chat_id=self._admin_chat_id, name=title[:MAX_TOPIC_NAME] or "чат"
        )
        return res.message_thread_id

    async def send_chat_message(
        self, chat_id: int, text: str, buttons: list[tuple[str, str]] | None = None
    ) -> int | None:
        """Сообщение в защищаемый чат (FR-023, капча). Возвращает message_id,
        чтобы потом это сообщение убрать - иначе чат зарастает капчами."""
        markup = None
        if buttons:
            markup = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text=label, callback_data=cb)] for label, cb in buttons
                ]
            )
        try:
            msg = await self._bot.send_message(chat_id=chat_id, text=text, reply_markup=markup)
            return msg.message_id
        except TelegramAPIError as e:
            log.warning("Не удалось отправить капчу в чат %s: %s", chat_id, e)
            return None

    async def send_topic_message(
        self, topic_id: int, text: str, buttons: list[tuple[str, str]] | None = None
    ) -> bool:
        markup = None
        if buttons:
            markup = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text=label, callback_data=cb)] for label, cb in buttons
                ]
            )
        kwargs: dict = {"chat_id": self._admin_chat_id, "text": text, "reply_markup": markup}
        if topic_id:  # None/0 -> топик General, шлем без message_thread_id
            kwargs["message_thread_id"] = topic_id
        # C-003: ошибку отправки (удалённый топик, лимит) гасим в False, не роняя
        # вызывающий код - бан уже применён, отчёт лучше потерять, чем упасть.
        return await self._do(lambda: self._bot.send_message(**kwargs))

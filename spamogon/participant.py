"""Действия участников защищаемого чата: /report (US-009).

Отделено от админ-команд: /report вызывается в самом защищаемом чате, а не в
топике админ-чата. Логика без aiogram - тестируется на фейке.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable

from . import reports
from .gateway import TelegramGateway
from .models import IncomingMessage, UserStatus
from .storage import Storage

log = logging.getLogger(__name__)

REPORT_RATE_LIMIT_S = 60  # не чаще 1 жалобы в минуту от пользователя (FR-011)


class ReportHandler:
    def __init__(
        self,
        *,
        storage: Storage,
        gateway: TelegramGateway,
        clock: Callable[[], float] = time.time,
    ):
        self._storage = storage
        self._gw = gateway
        self._clock = clock
        self._last_report: dict[tuple[int, int], float] = {}

    def _rate_limited(self, chat_id: int, reporter_id: int) -> bool:
        """Проверить и списать лимит жалоб жалобщика (FR-011, C-002).

        True - жалоба в окне, действий не выполнять. Лимит общий для reply- и
        bare-жалоб: поток /report (в т.ч. без reply) не должен жечь Telegram API.
        """
        now = self._clock()
        key = (chat_id, reporter_id)
        last = self._last_report.get(key)
        if last is not None and now - last < REPORT_RATE_LIMIT_S:
            return True
        self._last_report[key] = now
        return False

    async def report_no_target(
        self, chat_id: int, reporter_id: int, report_message_id: int
    ) -> None:
        """Bare /report без reply-цели: тоже под rate-limit (C-002).

        Раньше такой /report удалял команду в обход лимита - поток bare-жалоб жёг
        API. Теперь лимит списывается ПЕРЕД удалением: в окне - никаких действий.
        """
        if self._storage.get_chat(chat_id) is None:
            return
        if self._rate_limited(chat_id, reporter_id):
            return
        await self._gw.delete_message(chat_id, report_message_id)

    async def report(
        self,
        reported: IncomingMessage,
        *,
        reporter_id: int,
        reporter_name: str,
        report_message_id: int,
        resolve_target_privileged: Callable[[], Awaitable[bool]],
    ) -> None:
        """Жалоба reply-командой /report: форвард в топик с кнопками (US-009).

        C-002: rate-limit проверяется и списывается ПЕРЕД любыми сетевыми
        вызовами (delete, get_chat_member внутри resolve_target_privileged) -
        чтобы поток /report не жёг Telegram API и не доводил бота до 429.
        Лимит списывается даже для жалоб на админов/approved (иначе их можно
        слать без ограничения). Проверка привилегий - ленивая (callable), она
        стоит сетевого вызова и не должна выполняться для зарейтлимиченных.
        """
        chat = self._storage.get_chat(reported.chat_id)
        if chat is None:
            return

        if self._rate_limited(reported.chat_id, reporter_id):
            return

        # Лимит списан - только теперь тратим сеть.
        await self._gw.delete_message(reported.chat_id, report_message_id)

        target = self._storage.get_or_create_user(reported.chat_id, reported.user_id)
        # Жалоба на владельца/админа чата - молча игнорируем (их не модерируем).
        if await resolve_target_privileged():
            return
        # PROD-1: жалобу на approved-пользователя НЕ теряем молча - approved мог
        # стать спамером после одобрения. Роутим в админ-топик с пометкой; авто-
        # бана нет, решение за админом (кнопки модерации на месте).
        approved = target.status == UserStatus.APPROVED

        # C-007: форвардим исходное сообщение (с медиа-доказательством), затем
        # отдельным сообщением - атрибуцию жалобщика и кнопки модерации. Если
        # форвард не прошёл, а доказательство было медиа - честно помечаем это,
        # чтобы жалоба не ушла без пометки о недостающем доказательстве.
        forwarded = await self._gw.forward_to_topic(
            chat.topic_id, reported.chat_id, reported.message_id
        )
        # C-003×C-007: суффикс о недостающем медиа передаём В report_forward, чтобы
        # тело жалобы обрезалось С УЧЁТОМ суффикса. Иначе длинное media-сообщение
        # + суффикс перевалит 4096, Telegram отвергнет sendMessage - и жалоба с
        # кнопками потеряется.
        suffix = ""
        if not forwarded and reported.has_media:
            suffix = "\n⚠️ Не удалось приложить исходное сообщение (медиа-доказательство)."
        text = reports.report_forward(reported, reporter_name, approved=approved, suffix=suffix)
        buttons = [
            ("Забанить", reports.report_ban_cb(reported.chat_id, reported.user_id)),
            ("Игнор", reports.report_ignore_cb(reported.chat_id, reported.user_id)),
        ]
        # C-007 + R5: не проглатываем отказ отправки молча. Gateway гасит ошибки
        # API в False - один ретрай, затем громкий след в логе (жалоба не должна
        # бесследно исчезнуть).
        try:
            sent = await self._gw.send_topic_message(chat.topic_id, text, buttons=buttons)
            if not sent:
                sent = await self._gw.send_topic_message(chat.topic_id, text, buttons=buttons)
            if not sent:
                log.error(
                    "Жалоба не доставлена в топик после ретрая (chat=%s, target=%s)",
                    reported.chat_id, reported.user_id,
                )
        except Exception:
            log.exception("Не удалось отправить жалобу в топик (chat=%s)", reported.chat_id)
            raise

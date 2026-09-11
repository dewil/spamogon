"""Абстракция Telegram-действий (Protocol).

Бизнес-логика (pipeline, команды) зовет действия через этот интерфейс, а не
через aiogram напрямую - тогда она тестируется на фейке без сети. Боевая
реализация поверх aiogram.Bot - в handlers/telegram_gateway.py.
"""

from __future__ import annotations

import enum
from typing import Protocol


class BanOutcome(enum.Enum):
    """Исход попытки бана - flood (429) отличается от потери прав (B-004).

    OK        - забанен.
    FLOOD     - Telegram троттлит (429), ретраи исчерпаны; временный отказ,
                намерение НЕ снимать - reconcile добьёт позже.
    FORBIDDEN - устойчивый отказ (нет прав, чат недоступен); намерение снять,
                честно сообщить админу.
    """

    OK = "ok"
    FLOOD = "flood"
    FORBIDDEN = "forbidden"


class TelegramGateway(Protocol):
    async def delete_message(self, chat_id: int, message_id: int) -> bool: ...

    async def ban_member(self, chat_id: int, user_id: int) -> BanOutcome: ...

    async def unban_member(self, chat_id: int, user_id: int) -> bool: ...

    async def mute_member(self, chat_id: int, user_id: int) -> bool:
        """Замутить (restrictChatMember без прав) бессрочно; True при успехе."""
        ...

    async def unmute_member(self, chat_id: int, user_id: int) -> bool:
        """Снять мут (вернуть права по умолчанию); True при успехе."""
        ...

    async def get_member_status(self, chat_id: int, user_id: int) -> str | None:
        """Native-статус участника ("member"/"kicked"/...); None при ошибке."""
        ...

    async def missing_bot_rights(self, chat_id: int) -> list[str] | None:
        """Чего боту не хватает в чате для модерации (US-001).

        Пустой список - прав достаточно; None - проверить не удалось (это не
        равно "прав нет", см. AiogramGateway).
        """
        ...

    async def send_report(
        self, topic_id: int, text: str, unban_target: tuple[int, int] | None = None
    ) -> bool:
        """Отчет в топик; True при успешной доставке (R4: durable-доставка)."""
        ...

    async def send_notice(self, topic_id: int, text: str) -> None: ...

    async def forward_to_topic(self, topic_id: int, from_chat_id: int, message_id: int) -> bool:
        """Переслать исходное сообщение (с медиа) в топик; True при успехе."""
        ...

    async def create_topic(self, title: str) -> int:
        """Создать топик в админ-чате, вернуть его message_thread_id (US-001)."""
        ...

    async def send_chat_message(
        self, chat_id: int, text: str, buttons: list[tuple[str, str]] | None = None
    ) -> int | None:
        """Сообщение в САМ защищаемый чат (капча), возвращает message_id."""
        ...

    async def send_topic_message(
        self, topic_id: int, text: str, buttons: list[tuple[str, str]] | None = None
    ) -> None:
        """Отправить текст в топик; buttons - список (подпись, callback_data)."""
        ...

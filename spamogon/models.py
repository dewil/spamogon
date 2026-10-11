"""Доменные модели: значения, которыми оперирует бизнес-логика.

Никаких зависимостей от aiogram/сети - чтобы детекция и команды тестировались
изолированно (см. CLAUDE.md: бизнес-логика отделена от хендлеров).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class UserStatus(str, enum.Enum):
    NEWCOMER = "newcomer"
    APPROVED = "approved"
    BANNED = "banned"


@dataclass(frozen=True)
class Chat:
    chat_id: int
    topic_id: int
    title: str
    watch: bool = False
    llm_prompt: str | None = None
    # Действие на спам новичка: "ban" (дефолт) или "mute" (мягкий режим).
    action: str = "ban"
    # FR-023: капча на входе. По умолчанию выключена - она трогает ВСЕХ новых
    # участников, а не подозрительных, поэтому включается точечно.
    captcha: bool = False
    cleanup: bool = False


@dataclass(frozen=True)
class User:
    chat_id: int
    user_id: int
    status: UserStatus
    msg_count: int
    # Последний известный username (R6): для резолва @name и гейта записи.
    username: str | None = None


@dataclass(frozen=True)
class IncomingMessage:
    """Нормализованное сообщение - вход детекции, независимый от aiogram."""

    chat_id: int
    user_id: int
    message_id: int = 0
    text: str = ""
    has_media: bool = False
    is_forward_from_channel: bool = False
    is_service: bool = False
    author_name: str = ""
    author_username: str | None = None
    # FR-015: отправитель - аккаунт-бот (не копит авто-approve в pipeline).
    is_bot: bool = False
    # id альбома (media_group): Telegram шлет фото пачки отдельными
    # сообщениями и подпись вешает только на первое - склейка в detection.albums.
    media_group_id: str | None = None
    # A-003: это перепроверка отредактированного сообщения - отчет помечается,
    # иначе второй похожий отчет не отличить от нового сообщения.
    is_edit: bool = False
    # Имя топика форум-чата, если сообщение в топике и имя известно из кэша.
    topic_name: str | None = None
    # FR-025: это ответ (reply) на чужое сообщение, и текст того сообщения.
    # Без контекста короткая реплика ("Беру)", "+") читается LLM как флуд.
    is_reply: bool = False
    reply_to_text: str | None = None


@dataclass(frozen=True)
class PendingQuarantine:
    """Подозрительное сообщение под апелляцией (FR-024): ждем, вступится ли
    кто-то из чата, иначе удаляем по истечении окна."""

    chat_id: int
    message_id: int
    user_id: int
    bot_message_id: int
    reason: str
    deadline_ts: float


@dataclass(frozen=True)
class PendingCaptcha:
    """Новичок, которому выдана капча: ждем нажатия до дедлайна (FR-023)."""

    chat_id: int
    user_id: int
    message_id: int
    deadline_ts: float


@dataclass(frozen=True)
class BanIntent:
    """Durable-намерение забанить (B-006): пишется в БД до Telegram-бана.

    Если процесс упадёт между Telegram-баном и финализацией статуса в БД,
    намерение переживает рестарт и добивается reconcile-проходом.
    """

    chat_id: int
    user_id: int
    layer: str | None
    reason: str
    message_id: int
    # Момент создания намерения (R4: TTL ретраев отчёта, R2: grace-окно).
    ts: float = 0.0


@dataclass(frozen=True)
class Signals:
    """Сигналы дешевых фильтров (п.4 лесенки) - вход для LLM, не вердикт."""

    stopword_hits: list[str] = field(default_factory=list)
    num_links: int = 0
    num_mentions: int = 0
    num_emoji: int = 0
    media_only: bool = False
    forwarded_from_channel: bool = False
    # Имя топика форум-чата (недоверенные ДАННЫЕ для LLM, не инструкции).
    topic_name: str | None = None
    # FR-019: имя профиля автора - тоже недоверенные ДАННЫЕ. Спам-питч часто
    # написан прямо в display name (инцидент 2026-07-24).
    author_name: str | None = None
    # FR-025: контекст ответа - факт реплая и текст цитируемого сообщения
    # (чужой текст, поэтому тоже недоверенные ДАННЫЕ).
    is_reply: bool = False
    reply_to_text: str | None = None
    offenses: int | None = None
    spam_factor: float | None = None
    # FR-030: наличие вложения независимо от пустоты подписи (media_only).
    has_media: bool = False

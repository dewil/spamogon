"""Лесенка детекции (FR-002): порядок проверок с остановкой на первом вердикте.

Чистая функция решения: получает состояние (user, стоп-слова, промпт) и
инъецированные проверки (cas_check, llm_classify), возвращает Decision.
Побочные эффекты (бан, удаление, отчеты, счетчики) - на слое pipeline.
"""

from __future__ import annotations

import enum
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from ..models import IncomingMessage, Signals, User, UserStatus
from .filters import extract_signals
from .llm import LlmVerdict

CasCheck = Callable[[int], Awaitable[bool]]
LlmClassify = Callable[[str, Signals, str], Awaitable["LlmVerdict | None"]]


class Action(str, enum.Enum):
    SKIP = "skip"  # не проверяется (approved/админ/сервисное), счетчик не трогаем
    PASS_CLEAN = "pass_clean"  # новичок, ham - засчитать чистое сообщение
    BAN = "ban"  # спам - удалить+бан (или отчет в watch)
    LLM_UNAVAILABLE = "llm_unavailable"  # LLM не ответил - пропустить (fail-open)


@dataclass(frozen=True)
class Decision:
    action: Action
    layer: str | None = None  # "cas" | "llm" | None
    reason: str = ""
    signals: Signals | None = None


async def evaluate(
    msg: IncomingMessage,
    *,
    user: User,
    stopwords: list[str],
    system_prompt: str,
    is_privileged: bool,
    threshold: int,
    cas_check: CasCheck,
    llm_classify: LlmClassify,
) -> Decision:
    # 1-2. approved/админ/владелец/бот и сервисные сообщения - пропуск.
    if msg.is_service or is_privileged or user.status != UserStatus.NEWCOMER:
        return Decision(Action.SKIP)

    # 3. CAS: известный спамер -> бан без LLM.
    if await cas_check(msg.user_id):
        return Decision(Action.BAN, layer="cas", reason="в базе CAS")

    # 4. Дешевые фильтры -> сигналы (не вердикт).
    signals = extract_signals(msg, stopwords)

    # 4a. Нет текста - классифицировать нечего. LLM видит только текст и на
    # пустой строке домысливает вердикт: ложняк 2026-08-05 - фото без подписи
    # получило "спам: пустое сообщение". Картинку мы не анализируем, поэтому
    # пропускаем; известные спамеры уже отсеяны CAS выше, а серия таких
    # сообщений остается за флуд-слоем (burst).
    if not msg.text.strip():
        return Decision(Action.PASS_CLEAN, signals=signals)

    # 5. LLM: финальный вердикт.
    verdict = await llm_classify(msg.text, signals, system_prompt)
    if verdict is None:
        return Decision(Action.LLM_UNAVAILABLE, signals=signals)
    if verdict.is_spam:
        return Decision(Action.BAN, layer="llm", reason=verdict.reason, signals=signals)
    return Decision(Action.PASS_CLEAN, signals=signals)

"""Лесенка детекции (FR-002): порядок проверок с остановкой на первом вердикте.

Чистая функция решения: получает состояние (user, стоп-слова, промпт) и
инъецированные проверки (banlist_check, llm_classify), возвращает Decision.
Побочные эффекты (бан, удаление, отчеты, счетчики) - на слое pipeline.
"""

from __future__ import annotations

import enum
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from ..models import IncomingMessage, Signals, User, UserStatus
from .filters import extract_signals
from .jev import JevResult, JevShadow
from .llm import LlmVerdict


@dataclass(frozen=True)
class BanlistHit:
    source: str
    offenses: int | None = None
    spam_factor: float | None = None
    banned: bool = True


BanlistCheck = Callable[[int], Awaitable[BanlistHit | None]]
LlmClassify = Callable[[str, Signals, str], Awaitable["LlmVerdict | None"]]


class Action(str, enum.Enum):
    SKIP = "skip"  # не проверяется (approved/админ/сервисное), счетчик не трогаем
    PASS_CLEAN = "pass_clean"  # новичок, ham - засчитать чистое сообщение
    BAN = "ban"  # спам - удалить+бан (или отчет в watch)
    LLM_UNAVAILABLE = "llm_unavailable"  # LLM не ответил - пропустить (fail-open)


@dataclass(frozen=True)
class Decision:
    action: Action
    layer: str | None = None  # "cas" | "lols" | "llm" | None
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
    banlist_check: BanlistCheck,
    llm_classify: LlmClassify,
    jev_shadow: JevShadow | None = None,
) -> Decision:
    # 1-2. approved/админ/владелец и сервисные сообщения - пропуск.
    if msg.is_service or is_privileged or user.status != UserStatus.NEWCOMER:
        return Decision(Action.SKIP)

    # FR-026/027: репутация без флага бана - только сигнал для LLM.
    hit = await banlist_check(msg.user_id)
    if hit is not None and hit.banned:
        source = "CAS" if hit.source == "cas" else "lols"
        return Decision(Action.BAN, layer=hit.source, reason=f"в базе {source}")

    # 4. Дешевые фильтры -> сигналы (не вердикт).
    signals = extract_signals(msg, stopwords)
    if hit is not None:
        signals = replace(signals, offenses=hit.offenses, spam_factor=hit.spam_factor)

    # 4a. Нет текста - классифицировать нечего. LLM видит только текст и на
    # пустой строке домысливает вердикт: ложняк 2026-08-05 - фото без подписи
    # получило "спам: пустое сообщение". Картинку мы не анализируем, поэтому
    # пропускаем; известные спамеры уже отсеяны бан-листами выше, а серия таких
    # сообщений остается за флуд-слоем (burst).
    if not msg.text.strip():
        return Decision(Action.PASS_CLEAN, signals=signals)

    # FR-031: shadow сравнивает решения, но не участвует в модерации.
    shadow_result = None
    if jev_shadow is not None:
        try:
            shadow_result = await jev_shadow.check(msg, signals)
        except Exception:
            shadow_result = JevResult("unavailable")

    # 5. LLM: финальный вердикт.
    verdict = await llm_classify(msg.text, signals, system_prompt)
    if shadow_result is not None and shadow_result.status != "skipped":
        try:
            jev_shadow.record(shadow_result, "unavailable" if verdict is None
                              else "spam" if verdict.is_spam else "ham")
        except Exception:
            # Ошибка observer не меняет LLM/действие; чужой exception не логируем.
            pass
    if verdict is None:
        return Decision(Action.LLM_UNAVAILABLE, signals=signals)
    if verdict.is_spam:
        return Decision(Action.BAN, layer="llm", reason=verdict.reason, signals=signals)
    return Decision(Action.PASS_CLEAN, signals=signals)

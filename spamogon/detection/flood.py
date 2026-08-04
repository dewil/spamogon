"""Детектор флуда (FR-018): burst и повторы одного текста - без сети и LLM.

Дешевый детерминированный слой ПЕРЕД LLM. Две причины, зачем он нужен помимо
LLM-вердикта: при недоступной LLM лесенка работает fail-open (FR-005), и
спам-волна проходила целиком; и burst одинаковых сообщений - типовой сценарий
(инцидент 2026-07-24: бот вывалил три копии одного текста подряд).

Состояние - в памяти вызывающего (Pipeline), как остальные счетчики проекта:
переживать рестарт незачем, окна - секунды-минуты.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

# Нормализация: спамер меняет регистр, пробелы, эмодзи и пунктуацию, чтобы
# копии не выглядели копиями. Оставляем только буквы и цифры в нижнем регистре.
_KEEP_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# Ключи, по которым давно не писали, выбрасываются при следующей записи, чтобы
# словарь не рос по числу когда-либо писавших. Порог - с запасом над окнами.
STALE_FACTOR = 3

# Правило "копии" применяется только к содержательному тексту. Короткие повторы
# ("привет", "спасибо", "+", "да") - обычный человеческий шум, а не спам, и
# мутить за них нельзя (поймано регрессией на существующих тестах). Спам-копии
# длиннее: реальный инцидент 2026-07-24 - 18 символов после нормализации.
# Короткий флуд остается за правилом burst (много сообщений за короткое окно).
MIN_SAME_LEN = 15


def normalize(text: str) -> str:
    """Текст для сравнения "то же самое сообщение": без регистра, эмодзи и пунктуации."""
    cleaned = _KEEP_RE.sub("", text or "")
    return _SPACE_RE.sub(" ", cleaned).strip().lower()


@dataclass(frozen=True)
class FloodHit:
    kind: str  # "same" - повторы одного текста, "burst" - много сообщений подряд
    count: int
    reason: str
    # id ПЕРВОГО сообщения серии: отчет ведет на начало флуда, а не на
    # последнее сообщение - иначе непонятно, с чего все началось.
    first_message_id: int = 0


class FloodTracker:
    def __init__(
        self,
        *,
        window_any_s: float,
        max_any: int,
        window_same_s: float,
        max_same: int,
    ):
        self._window_any_s = window_any_s
        self._max_any = max_any
        self._window_same_s = window_same_s
        self._max_same = max_same
        # (chat_id, user_id) -> deque[(ts, normalized_text, message_id)]
        self._history: dict[tuple[int, int], deque[tuple[float, str, int]]] = {}

    def tracked_keys(self) -> int:
        """Сколько ключей держится в памяти (для тестов и диагностики)."""
        return len(self._history)

    def record(
        self,
        chat_id: int,
        user_id: int,
        text: str,
        now: float,
        message_id: int = 0,
        has_media: bool = False,
    ) -> FloodHit | None:
        """Учесть сообщение и вернуть вердикт, если сработал порог.

        has_media выводит сообщение из правила "копии": при фото/видео полезная
        нагрузка в медиа, а подпись у серии объявлений повторяется штатно
        (инцидент 2026-08-04: три РАЗНЫХ фото с одной подписью в топике
        "Барахолка" домового чата были приняты за спам-копии). Сравнивать
        медиа мы не умеем, поэтому по тексту такие сообщения не судим - для них
        остается только burst.

        После вердикта история ключа чистится: иначе каждое следующее сообщение
        флудера давало бы новый вердикт (мут уже применен, отчеты бы дублировались).
        """
        self._prune(now)
        key = (chat_id, user_id)
        # Медиа под правило копий не идет - в истории у него пустой текст, как у
        # сообщения без подписи.
        norm = "" if has_media else normalize(text)
        hist = self._history.setdefault(key, deque())
        hist.append((now, norm, message_id))
        # Держим в очереди только то, что может попасть хотя бы в одно окно.
        horizon = now - max(self._window_any_s, self._window_same_s)
        while hist and hist[0][0] < horizon:
            hist.popleft()

        same_rows = []
        if len(norm) >= MIN_SAME_LEN:
            same_rows = [r for r in hist if r[1] == norm and now - r[0] <= self._window_same_s]
        if len(same_rows) >= self._max_same:
            del self._history[key]
            return FloodHit(
                kind="same",
                count=len(same_rows),
                reason=f"{len(same_rows)} одинаковых сообщения за {int(self._window_same_s)} с",
                first_message_id=same_rows[0][2],
            )

        burst_rows = [r for r in hist if now - r[0] <= self._window_any_s]
        if len(burst_rows) >= self._max_any:
            del self._history[key]
            return FloodHit(
                kind="burst",
                count=len(burst_rows),
                reason=f"{len(burst_rows)} сообщений за {int(self._window_any_s)} с",
                first_message_id=burst_rows[0][2],
            )
        return None

    def _prune(self, now: float) -> None:
        stale = now - max(self._window_any_s, self._window_same_s) * STALE_FACTOR
        for key, hist in list(self._history.items()):
            if not hist or hist[-1][0] < stale:
                del self._history[key]

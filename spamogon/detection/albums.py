"""Склейка альбомов (media_group): несколько фото одной публикации.

Telegram шлет альбом отдельными сообщениями и вешает подпись только на первое
фото - остальные приходят с пустым текстом. Для детекции это ломало три вещи
(ложняк 2026-08-05):

- проверялась только часть с подписью, прочие уходили в "нет текста";
- вердикт по подписи не распространялся на соседние фото - удалялось одно
  сообщение из четырех;
- для флуд-слоя альбом выглядел как N сообщений подряд, а это одна публикация.

Состояние - в памяти процесса, как остальные счетчики: альбом живет секунды,
переживать рестарт незачем.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _Group:
    caption: str = ""
    message_ids: list[int] = field(default_factory=list)
    ts: float = 0.0
    reported: bool = False
    spam: bool = False
    clean_counted: bool = False


class AlbumTracker:
    def __init__(self, *, ttl_s: float = 300.0):
        self._ttl_s = ttl_s
        self._groups: dict[tuple[int, str], _Group] = {}

    def tracked_groups(self) -> int:
        """Сколько групп держится в памяти (для тестов и диагностики)."""
        return len(self._groups)

    def remember(self, chat_id: int, group_id: str, message_id: int, text: str,
                 now: float) -> str:
        """Учесть часть альбома и вернуть текст, по которому ее судить.

        Своя подпись важнее групповой; если своей нет - берем подпись группы.
        Подписи еще нет (часть пришла раньше подписанной) - пусто: такое
        сообщение просто пропускается, а проверка случится на части с подписью.
        """
        self._prune(now)
        key = (chat_id, group_id)
        g = self._groups.setdefault(key, _Group(ts=now))
        g.ts = now
        if message_id not in g.message_ids:
            g.message_ids.append(message_id)
        own = (text or "").strip()
        if own:
            if not g.caption:
                g.caption = own
            return own
        return g.caption

    def is_first(self, chat_id: int, group_id: str, message_id: int, now: float) -> bool:
        """Первая ли это часть альбома. Для флуд-слоя альбом - одно сообщение."""
        self._prune(now)
        key = (chat_id, group_id)
        g = self._groups.setdefault(key, _Group(ts=now))
        g.ts = now
        if message_id not in g.message_ids:
            g.message_ids.append(message_id)
        return g.message_ids[0] == message_id

    def message_ids(self, chat_id: int, group_id: str) -> list[int]:
        """Все известные части альбома - чтобы удалить публикацию целиком."""
        g = self._groups.get((chat_id, group_id))
        return list(g.message_ids) if g else []

    def claim_report(self, chat_id: int, group_id: str) -> bool:
        """Застолбить право на отчет: один вердикт на альбом, а не на часть.

        Возвращает True первому вызвавшему, False - остальным.
        """
        g = self._groups.get((chat_id, group_id))
        if g is None:
            return True
        if g.reported:
            return False
        g.reported = True
        return True

    def claim_clean(self, chat_id: int, group_id: str) -> bool:
        """Зачесть чистый альбом один раз за время его жизни в трекере."""
        g = self._groups.get((chat_id, group_id))
        if g is None:
            return True
        if g.spam or g.clean_counted:
            return False
        g.clean_counted = True
        return True

    def mark_spam(self, chat_id: int, group_id: str) -> None:
        """Пометить альбом спамом: опоздавшие части удаляем без нового разбора."""
        g = self._groups.get((chat_id, group_id))
        if g is not None:
            g.spam = True

    def is_spam(self, chat_id: int, group_id: str) -> bool:
        g = self._groups.get((chat_id, group_id))
        return bool(g and g.spam)

    def _prune(self, now: float) -> None:
        for key, g in list(self._groups.items()):
            if now - g.ts > self._ttl_s:
                del self._groups[key]

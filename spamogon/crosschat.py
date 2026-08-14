"""Кросс-чатовая реакция на бан (FR-022).

Спамер, пойманный в одном чате владельца, обычно ходит и по остальным. Бот
обслуживает все чаты одним процессом, поэтому знает о них и может отреагировать
сразу - но соразмерно:

- **ручной бан** (решение человека, доверия больше) -> бан и в остальных чатах;
- **автовердикт** (LLM, CAS, флуд - бывает ошибочным) -> мут: человек остается
  в чате, ограничение обратимо кнопкой.

Правила разных чатов не совпадают, поэтому вышвыривать отовсюду за нарушение в
одном месте несоразмерно (решение dwl 2026-08-14). Снятие ограничения - только
в том чате, где оно наложено: разбан в исходном чате остальных не касается.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import reports

# Трогаем только тех, кто реально состоит в чате. Админов и владельцев чужих
# чатов не ограничиваем никогда, "left"/"kicked" ограничивать бессмысленно -
# Telegram создаст запись впрок, а мы получим мусор и ложную строку в сводке.
_ACTIONABLE_STATUSES = {"member", "restricted"}


@dataclass
class Propagation:
    """Что получилось сделать - для сводки в топик исходного чата."""

    acted: list[str] = field(default_factory=list)      # где ограничили
    notified: list[str] = field(default_factory=list)   # watch: только сообщили
    failed: list[str] = field(default_factory=list)     # не хватило прав


async def propagate_ban(storage, gateway, *, origin_chat_id: int, user_id: int,
                        manual: bool) -> Propagation:
    """Разнести реакцию по остальным чатам владельца."""
    res = Propagation()
    origin = storage.get_chat(origin_chat_id)
    origin_title = origin.title if origin else str(origin_chat_id)
    for chat in storage.list_chats():
        if chat.chat_id == origin_chat_id:
            continue
        status = await gateway.get_member_status(chat.chat_id, user_id)
        if status not in _ACTIONABLE_STATUSES:
            continue
        if chat.watch:
            # Чат в обучении действий не выполняет по определению, но молчать
            # нельзя - админ должен знать, что человек под подозрением.
            await gateway.send_topic_message(
                chat.topic_id,
                reports.cross_chat_notice(origin_title, user_id, manual=manual, watch=True),
            )
            res.notified.append(chat.title)
            continue
        if manual:
            ok = await _apply_ban(storage, gateway, chat, user_id)
        else:
            ok = await _apply_mute(storage, gateway, chat, user_id)
        if not ok:
            res.failed.append(chat.title)
            continue
        res.acted.append(chat.title)
        storage.log_event(chat.chat_id, user_id, kind="cross_ban" if manual else "cross_mute",
                          layer="crosschat")
        button = ("Разбанить", reports.unban_cb(chat.chat_id, user_id)) if manual else \
                 ("Размутить", reports.unmute_cb(chat.chat_id, user_id))
        await gateway.send_topic_message(
            chat.topic_id,
            reports.cross_chat_notice(origin_title, user_id, manual=manual, watch=False),
            buttons=[button],
        )
    return res


async def _apply_ban(storage, gateway, chat, user_id: int) -> bool:
    from .gateway import BanOutcome

    outcome = await gateway.ban_member(chat.chat_id, user_id)
    if outcome != BanOutcome.OK:
        return False
    storage.ban_user(chat.chat_id, user_id)
    return True


async def _apply_mute(storage, gateway, chat, user_id: int) -> bool:
    # В соседнем чате строки пользователя может не быть вовсе (он там молчал),
    # а set_muted - это UPDATE: без заведенной строки мут записался бы молча
    # мимо БД, и бот считал бы человека неограниченным (поймано тестом).
    storage.get_or_create_user(chat.chat_id, user_id)
    if storage.is_muted(chat.chat_id, user_id):
        return False
    if not await gateway.mute_member(chat.chat_id, user_id):
        return False
    storage.set_muted(chat.chat_id, user_id, True)
    return True

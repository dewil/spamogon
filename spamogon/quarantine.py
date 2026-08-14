"""Карантин с апелляцией (FR-024): кнопка "Это не спам" вместо мгновенного бана.

Идея dwl: при подозрении бот не рубит сразу, а реплаит на сообщение кнопкой и
даёт чату короткое окно. Кто-то из живых участников вступился - сообщение
остаётся и засчитывается автору как чистое. Никто не нажал - бот удаляет и
подозрительное сообщение, и свою реплику.

Границы, важные для понимания:

- **режим чата, а не отдельный слой.** Вердикт LLM у нас бинарный (spam/ham),
  "средней зоны уверенности" она не отдаёт, поэтому карантин включается как
  третий режим `/action quarantine` рядом с ban и mute;
- **имеет смысл только в оживлённом чате.** В тихом никто не успеет нажать за
  окно, и карантин выродится в то же удаление, но с задержкой - зато спам
  повисит на виду. Поэтому режим включается точечно;
- **автор за себя не вступается** - иначе спамер спасает свой спам сам;
- **таймаут не банит.** Удаляем сообщение, человек остаётся в чате: это мягкий
  режим для спорных случаев, а не замена бану.
"""

from __future__ import annotations

import logging
import time

from . import reports

log = logging.getLogger(__name__)

# Окно апелляции. Короткое намеренно (решение dwl): спам не должен долго висеть
# на виду, а в живом чате десяти секунд хватает, чтобы кто-то среагировал.
QUARANTINE_WINDOW_S = 10.0


async def start_quarantine(storage, gateway, chat_id: int, user_id: int, message_id: int,
                           reason: str, clock=time.time) -> bool:
    """Поставить сообщение под апелляцию: реплика с кнопкой в самом чате."""
    if storage.has_pending_quarantine(chat_id, message_id):
        return False
    bot_message_id = await gateway.send_chat_message(
        chat_id,
        reports.quarantine_prompt(reason, QUARANTINE_WINDOW_S),
        buttons=[("Это не спам", reports.vouch_cb(chat_id, message_id))],
    )
    if not bot_message_id:
        # Реплика не ушла - окна апелляции не будет; сообщение оставляем как
        # есть и честно сообщаем в топик, а не удаляем молча.
        chat = storage.get_chat(chat_id)
        if chat is not None:
            await gateway.send_topic_message(
                chat.topic_id, reports.quarantine_failed_notice(user_id, message_id)
            )
        return False
    storage.add_pending_quarantine(chat_id, message_id, user_id, bot_message_id, reason,
                                   deadline_ts=clock() + QUARANTINE_WINDOW_S)
    storage.log_event(chat_id, user_id, kind="quarantine", layer="quarantine")
    return True


async def vouch(storage, gateway, chat_id: int, message_id: int, voucher_id: int) -> bool:
    """За сообщение вступились: оставляем его, реплику бота убираем."""
    pending = storage.get_pending_quarantine(chat_id, message_id)
    if pending is None:
        return False
    if voucher_id == pending.user_id:
        # Автор за себя не вступается - иначе кнопка бесполезна.
        return False
    storage.clear_pending_quarantine(chat_id, message_id)
    await gateway.delete_message(chat_id, pending.bot_message_id)
    # Сообщение признано нормальным - засчитываем автору как чистое, но
    # approve целиком не выдаем: поручились за одно сообщение, а не за человека.
    storage.count_clean_message(chat_id, pending.user_id, threshold=3)
    storage.log_event(chat_id, pending.user_id, kind="quarantine_vouched", layer="quarantine")
    chat = storage.get_chat(chat_id)
    if chat is not None:
        await gateway.send_topic_message(
            chat.topic_id, reports.quarantine_vouched_notice(pending.user_id, voucher_id)
        )
    return True


async def sweep_expired(storage, gateway, now: float) -> int:
    """Добить просроченные карантины: удалить сообщение и реплику бота."""
    done = 0
    for pending in storage.list_expired_quarantines(now):
        storage.clear_pending_quarantine(pending.chat_id, pending.message_id)
        await gateway.delete_message(pending.chat_id, pending.message_id)
        await gateway.delete_message(pending.chat_id, pending.bot_message_id)
        storage.log_event(pending.chat_id, pending.user_id, kind="quarantine_expired",
                          layer="quarantine")
        done += 1
        chat = storage.get_chat(pending.chat_id)
        if chat is not None:
            await gateway.send_topic_message(
                chat.topic_id,
                reports.quarantine_expired_notice(pending.user_id, pending.reason),
            )
    return done

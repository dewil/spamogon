"""Капча на входе (FR-023): подтверди кнопкой, иначе кик.

Единственная фича бота, которая трогает ВСЕХ новых участников, а не
подозрительных, поэтому включается точечно (`/captcha on`) и по умолчанию
выключена. Проверка намеренно простая - одна кнопка: она отсекает автоматы,
которые вступают и сразу постят, и почти не мешает живому человеку.

Не нажал за отведенное время - **кик, а не бан**: человек может вернуться по
той же ссылке и пройти проверку заново (решение dwl 2026-08-14). Кик делается
парой ban+unban - в Bot API это единственный способ выкинуть, не оставив
человека в черном списке.

Ожидания durable (таблица pending_captchas): рестарт процесса не должен
оставлять новичка в муте навсегда - недожатые капчи добивает reconcile.
"""

from __future__ import annotations

import logging
import time

from . import reports
from .gateway import BanOutcome

log = logging.getLogger(__name__)

# Сколько ждать нажатия. Пять минут - человек успевает заметить сообщение, а
# автомат столько не ждет: он постит сразу после вступления.
CAPTCHA_TIMEOUT_S = 300.0


async def challenge(storage, gateway, chat_id: int, user_id: int, name: str,
                    clock=time.time) -> bool:
    """Выдать капчу вошедшему: мут + сообщение с кнопкой в самом чате."""
    chat = storage.get_chat(chat_id)
    if chat is None or not chat.captcha:
        return False
    if chat.watch:
        # В обучении бот действий не выполняет по определению - мутить
        # новичков тем более (иначе watch перестает быть watch).
        return False
    if storage.has_pending_captcha(chat_id, user_id):
        return False
    if not await gateway.mute_member(chat_id, user_id):
        log.warning("капча: не удалось замутить %s в %s - пропускаем", user_id, chat_id)
        return False
    message_id = await gateway.send_chat_message(
        chat_id,
        reports.captcha_prompt(name, user_id, CAPTCHA_TIMEOUT_S),
        buttons=[("Подтвердить", reports.captcha_cb(chat_id, user_id))],
    )
    if not message_id:
        # Сообщение не ушло - человек остался бы в немом чате без объяснения.
        await gateway.unmute_member(chat_id, user_id)
        return False
    storage.add_pending_captcha(chat_id, user_id, message_id,
                                deadline_ts=clock() + CAPTCHA_TIMEOUT_S)
    storage.log_event(chat_id, user_id, kind="captcha_shown", layer="captcha")
    return True


async def pass_captcha(storage, gateway, chat_id: int, user_id: int) -> bool:
    """Кнопку нажал тот, кому она выдана: снять мут и убрать сообщение."""
    rows = [c for c in storage.list_expired_captchas(now=float("inf"))
            if c.chat_id == chat_id and c.user_id == user_id]
    if not rows:
        # Нажатие без ожидания: чужая кнопка или повтор по старому сообщению.
        return False
    pending = rows[0]
    storage.clear_pending_captcha(chat_id, user_id)
    await gateway.unmute_member(chat_id, user_id)
    await gateway.delete_message(chat_id, pending.message_id)
    storage.log_event(chat_id, user_id, kind="captcha_passed", layer="captcha")
    return True


async def sweep_expired(storage, gateway, now: float) -> int:
    """Добить просроченные капчи: кик + уборка. Возвращает число киков."""
    kicked = 0
    for pending in storage.list_expired_captchas(now):
        chat = storage.get_chat(pending.chat_id)
        storage.clear_pending_captcha(pending.chat_id, pending.user_id)
        await gateway.delete_message(pending.chat_id, pending.message_id)
        outcome = await gateway.ban_member(pending.chat_id, pending.user_id)
        if outcome != BanOutcome.OK:
            log.warning("капча: не удалось кикнуть %s из %s", pending.user_id, pending.chat_id)
            continue
        # Кик, а не бан: сразу снимаем, чтобы человек мог вернуться по ссылке.
        await gateway.unban_member(pending.chat_id, pending.user_id)
        storage.log_event(pending.chat_id, pending.user_id, kind="captcha_kick", layer="captcha")
        kicked += 1
        if chat is not None:
            await gateway.send_topic_message(
                chat.topic_id, reports.captcha_kick_notice(pending.user_id)
            )
    return kicked

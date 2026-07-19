"""Оркестрация обработки сообщения новичка: лесенка -> действия и отчеты.

Связывает storage, лесенку детекции и gateway. Здесь живут побочные эффекты
(бан/удаление, отчеты, счетчик новичка, лог событий, троттлинг fail-open).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from . import reports
from .config import Config
from .detection.hardfilter import hard_hit
from .detection.ladder import Action, evaluate
from .detection.llm import LlmVerdict
from .gateway import BanOutcome, TelegramGateway
from .models import IncomingMessage, Signals, UserStatus
from .storage import Storage

log = logging.getLogger(__name__)

LLM_NOTICE_THROTTLE_S = 300  # не чаще раза в 5 минут на чат (FR-005)
RECONCILE_INTERVAL_S = 60  # период фонового добивания незавершённых банов (B-004/B-006b)
VETERAN_ALERT_THROTTLE_S = 600  # hard-алерт на (чат, юзер) не чаще раза в 10 минут

CasCheck = Callable[[int], Awaitable[bool]]
LlmClassify = Callable[[str, Signals, str], Awaitable["LlmVerdict | None"]]


class Pipeline:
    def __init__(
        self,
        *,
        storage: Storage,
        gateway: TelegramGateway,
        config: Config,
        cas_check: CasCheck,
        llm_classify: LlmClassify,
        clock: Callable[[], float] = time.time,
    ):
        self._storage = storage
        self._gw = gateway
        self._config = config
        self._cas_check = cas_check
        self._llm_classify = llm_classify
        self._clock = clock
        self._last_llm_notice: dict[int, float] = {}
        self._last_veteran_alert: dict[tuple[int, int], float] = {}

    async def handle(
        self, msg: IncomingMessage, *, is_privileged: bool, count_clean: bool = True
    ) -> None:
        chat = self._storage.get_chat(msg.chat_id)
        if chat is None:
            return
        user = self._storage.get_or_create_user(msg.chat_id, msg.user_id)
        stopwords = self._storage.list_stopwords(msg.chat_id)
        # Имя топика форум-чата едет в LLM через Signals (user-часть, данные) -
        # см. filters.extract_signals; в операторский system_prompt не подмешиваем
        # (codex: имя топика - недоверенный ввод, вектор prompt injection).
        decision = await evaluate(
            msg,
            user=user,
            stopwords=stopwords,
            system_prompt=chat.llm_prompt or "",
            is_privileged=is_privileged,
            threshold=self._config.newcomer_threshold,
            cas_check=self._cas_check,
            llm_classify=self._llm_classify,
        )

        if decision.action == Action.SKIP:
            return

        if decision.action == Action.LLM_UNAVAILABLE:
            await self._notify_llm_unavailable(chat.chat_id, chat.topic_id)
            return

        if decision.action == Action.PASS_CLEAN:
            # Edit новичка перепроверяется на спам, но не засчитывается как новое
            # чистое сообщение (A-004): иначе message + N edit -> ложный approve.
            if not count_clean:
                return
            self._storage.log_event(msg.chat_id, msg.user_id, kind="check")
            self._storage.count_clean_message(
                msg.chat_id, msg.user_id, self._config.newcomer_threshold
            )
            return

        # decision.action == Action.BAN.
        # Перечитываем состояние НЕПОСРЕДСТВЕННО перед enforcement: за время
        # LLM (await) админ мог approve/unban (B-002 TOCTOU) или конкурентная
        # ветка уже забанила (B-003 идемпотентность); watch мог включиться.
        fresh_chat = self._storage.get_chat(msg.chat_id)
        fresh_user = self._storage.get_or_create_user(msg.chat_id, msg.user_id)
        if fresh_chat is None or fresh_user.status != UserStatus.NEWCOMER:
            return
        self._storage.log_event(msg.chat_id, msg.user_id, kind="check", layer=decision.layer)
        if fresh_chat.watch:
            await self._watch_detect(msg, fresh_chat.topic_id, decision)
        else:
            await self._enforce_ban(msg, fresh_chat.topic_id, decision)

    async def handle_veteran(self, msg: IncomingMessage, *, is_privileged: bool) -> None:
        """Always-on hard-фильтр для approved-пользователей (этап-2, фича 1).

        Лесенка проверяет только новичков - старожил, начавший рекламировать
        запрещённое, выпадал из детекции навсегда. Здесь на каждое его сообщение
        дешёвый локальный hard-фильтр (без сети/LLM); хит -> НЕ авто-бан, а алерт
        в топик чата с кнопками бан/игнор (человек решает; переиспользуются
        callbacks rban/rign из /report). Владелец/админы не проверяются.
        """
        if is_privileged:
            return
        chat = self._storage.get_chat(msg.chat_id)
        if chat is None:
            return
        phrase = hard_hit(msg.text)
        if phrase is None:
            return
        # Троттлинг per (чат, юзер): серия сообщений с hard-фразой - один алерт
        # в окно, чтобы не залить топик. Окно закрыто по времени первого алерта.
        now = self._clock()
        key = (msg.chat_id, msg.user_id)
        last = self._last_veteran_alert.get(key, float("-inf"))
        if now - last < VETERAN_ALERT_THROTTLE_S:
            return
        # Оптимистичное списание окна ДО await (нет гонки конкурентных апдейтов);
        # при неуспехе доставки - откат (codex: иначе алерт терялся, а юзер
        # "замолкал" на все окно). Заодно чистим протухшие ключи (рост памяти).
        self._last_veteran_alert = {
            k: v
            for k, v in self._last_veteran_alert.items()
            if now - v < VETERAN_ALERT_THROTTLE_S
        }
        self._last_veteran_alert[key] = now
        # Форвард-доказательство (как у /report); текст алерта уходит даже если
        # форвард не прошёл - лучше алерт без вложения, чем тишина.
        await self._gw.forward_to_topic(chat.topic_id, msg.chat_id, msg.message_id)
        text = reports.veteran_alert(msg, phrase)
        buttons = [
            # hban/hmut несут message_id: оба удаляют рекламное сообщение;
            # мут - мягкая альтернатива бану (старожил остаётся в чате).
            ("Забанить", reports.veteran_ban_cb(msg.chat_id, msg.user_id, msg.message_id)),
            ("Мут", reports.veteran_mute_cb(msg.chat_id, msg.user_id, msg.message_id)),
            ("Игнор", reports.report_ignore_cb(msg.chat_id, msg.user_id)),
        ]
        delivered = False
        try:
            delivered = bool(await self._gw.send_topic_message(chat.topic_id, text, buttons=buttons))
        finally:
            if not delivered:
                # Откат окна: следующий хит снова попробует доставить алерт.
                self._last_veteran_alert.pop(key, None)
        if delivered:
            # Событие пишем только по факту доставленного алерта.
            self._storage.log_event(msg.chat_id, msg.user_id, kind="hard_alert", layer="hard")

    async def _watch_detect(self, msg, topic_id, decision) -> None:
        self._storage.log_event(msg.chat_id, msg.user_id, kind="watch_detect", layer=decision.layer)
        text = reports.ban_report(msg, decision.layer, decision.reason, watch=True)
        await self._gw.send_report(topic_id, text, unban_target=None)

    async def _enforce_ban(self, msg, topic_id, decision) -> None:
        # B-006 + B-003: атомарно столбим durable-намерение ДО Telegram-бана.
        # Если упадём между Telegram-баном и записью статуса, намерение переживёт
        # рестарт (reconcile_pending_bans). Одновременно это замок идемпотентности:
        # конкурентная ветка того же новичка получит False и не забанит повторно.
        if not self._storage.claim_ban_intent(
            msg.chat_id, msg.user_id, decision.layer, decision.reason, msg.message_id
        ):
            return
        await self._gw.delete_message(msg.chat_id, msg.message_id)
        # ЭТАП-2: admin-race ghost ban, см. docs/dev/todo-mvp-fixes-r4.md (B2/B6a).
        # Если админ approve/unban ровно в миллисекундной гонке с этим сетевым
        # ban_member, возможен ghost-ban (забанен в Telegram, APPROVED в БД) без
        # компенсации. Полный откат = transactional outbox этапа 2, вне MVP.
        # Восстановимо вручную: админ повторно разбанит.
        outcome = await self._gw.ban_member(msg.chat_id, msg.user_id)
        if outcome == BanOutcome.FLOOD:
            # B-004: flood (429) - это троттлинг, а не потеря прав. Намерение НЕ
            # снимаем (reconcile добьёт при следующем проходе) и не врём «нет прав».
            self._storage.log_event(msg.chat_id, msg.user_id, kind="ban_deferred", layer=decision.layer)
            return
        if outcome == BanOutcome.FORBIDDEN:
            self._storage.clear_ban_intent(msg.chat_id, msg.user_id)
            await self._gw.send_notice(
                topic_id, f"Не удалось забанить {msg.user_id}: у бота нет прав в чате."
            )
            return
        # B-002 TOCTOU: за время delete/ban (сеть) админ мог approve. Пишем BANNED
        # только если статус ещё не approved админским действием; иначе уважаем
        # решение админа и не затираем approved.
        if not self._storage.mark_banned(msg.chat_id, msg.user_id):
            self._storage.clear_ban_intent(msg.chat_id, msg.user_id)
            return
        self._storage.log_event(msg.chat_id, msg.user_id, kind="ban", layer=decision.layer)
        # Бан финализирован в БД - намерение можно снять; отчёт best-effort.
        self._storage.clear_ban_intent(msg.chat_id, msg.user_id)
        text = reports.ban_report(msg, decision.layer, decision.reason, watch=False)
        await self._gw.send_report(topic_id, text, unban_target=(msg.chat_id, msg.user_id))

    async def reconcile_pending_bans(self) -> None:
        """Добить незавершённые баны после рестарта (B-006).

        Для каждого сохранённого намерения повторяем Telegram-бан (идемпотентно)
        и финализируем статус/лог/отчёт, затем снимаем намерение. Так теневой бан
        (Telegram забанил, БД - нет) устраняется при следующем старте.
        """
        for intent in self._storage.list_ban_intents():
            chat = self._storage.get_chat(intent.chat_id)
            if chat is None:
                self._storage.clear_ban_intent(intent.chat_id, intent.user_id)
                continue
            # B-006a: сверяем статус ДО повторного бана. Если за простой админ
            # вручную approve/разбанил новичка, намерение устарело - снимаем его
            # и НЕ баним повторно (иначе рестарт перебанивал бы разбаненного).
            user = self._storage.get_or_create_user(intent.chat_id, intent.user_id)
            if user.status == UserStatus.APPROVED:
                self._storage.clear_ban_intent(intent.chat_id, intent.user_id)
                continue
            # ЭТАП-2: admin-race ghost ban, см. docs/dev/todo-mvp-fixes-r4.md (B2/B6a).
            # Проверка статуса выше не покрывает ручной Telegram-unban во время
            # re-ban (native-unban не отражён в БД) - защита от этого требует
            # сверки native-состояния и компенсации (transactional outbox, этап 2).
            outcome = await self._gw.ban_member(intent.chat_id, intent.user_id)
            if outcome == BanOutcome.FLOOD:
                # B-004: flood - оставляем намерение, добьём на следующем проходе.
                continue
            if outcome == BanOutcome.FORBIDDEN:
                self._storage.clear_ban_intent(intent.chat_id, intent.user_id)
                await self._gw.send_notice(
                    chat.topic_id,
                    f"После рестарта не удалось добить бан {intent.user_id}: нет прав.",
                )
                continue
            self._storage.ban_user(intent.chat_id, intent.user_id)
            self._storage.log_event(
                intent.chat_id, intent.user_id, kind="ban", layer=intent.layer
            )
            self._storage.clear_ban_intent(intent.chat_id, intent.user_id)
            # B-006b: полноценный отчёт с кнопкой разбана, а не голый notice -
            # админ должен иметь ту же кнопку, что и в обычном пути бана.
            text = reports.reconcile_ban_report(intent)
            await self._gw.send_report(
                chat.topic_id, text, unban_target=(intent.chat_id, intent.user_id)
            )

    async def run_periodic_reconcile(
        self,
        *,
        interval_s: float = RECONCILE_INTERVAL_S,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """Фоновая задача: периодически добивает незавершённые баны (B-004/B-006b).

        Стартовый reconcile в __main__ ловит только баны, зависшие ДО запуска.
        Но intent может зависнуть и в рантайме (flood/краш между Telegram-баном и
        записью статуса) - без периодического прохода флудящий юзер остаётся не
        забанен, а отчёт (B-006b) не уходит до следующего рестарта. Эта задача
        крутится рядом с long-polling: раз в interval_s идемпотентно прогоняет
        reconcile_pending_bans (дожимает бан, шлёт отчёт с кнопкой разбана, снимает
        intent). Останавливается через cancel() при shutdown. Ошибку одного прохода
        глотаем и логируем - разовый сбой не должен убивать задачу навсегда.
        """
        while True:
            await sleep(interval_s)
            try:
                await self.reconcile_pending_bans()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Периодический reconcile сорвался, продолжаем цикл")

    async def _notify_llm_unavailable(self, chat_id: int, topic_id: int) -> None:
        now = self._clock()
        last = self._last_llm_notice.get(chat_id, float("-inf"))
        if now - last < LLM_NOTICE_THROTTLE_S:
            return
        self._last_llm_notice[chat_id] = now
        await self._gw.send_notice(topic_id, "LLM недоступен, сообщение пропущено.")

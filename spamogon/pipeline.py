"""Оркестрация обработки сообщения новичка: лесенка -> действия и отчеты.

Связывает storage, лесенку детекции и gateway. Здесь живут побочные эффекты
(бан/удаление, отчеты, счетчик новичка, лог событий, троттлинг fail-open).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Awaitable, Callable

from . import reports
from .captcha import challenge as captcha_challenge, sweep_expired
from .crosschat import propagate_ban
from .quarantine import QUARANTINE_WINDOW_S, start_quarantine
from .quarantine import sweep_expired as sweep_quarantines
from .config import Config
from .detection.albums import AlbumTracker
from .detection.flood import FloodTracker
from .detection.hardfilter import hard_hit
from .detection.jev import JevShadow
from .detection.ladder import Action, BanlistCheck, Decision, evaluate
from .detection.llm import LlmVerdict
from .gateway import BanOutcome, TelegramGateway
from .models import IncomingMessage, Signals, UserStatus
from .storage import Storage

log = logging.getLogger(__name__)

LLM_NOTICE_THROTTLE_S = 300  # не чаще раза в 5 минут на чат (FR-005)
RECONCILE_INTERVAL_S = 60  # период фонового добивания незавершённых банов (B-004/B-006b)
RECONCILE_GRACE_S = 120  # R2: runtime-reconcile не трогает intent моложе grace (in-flight enforce)
INTENT_REPORT_TTL_S = 86400  # R4: сколько дожимать доставку отчёта, прежде чем сдаться
VETERAN_ALERT_THROTTLE_S = 600  # hard-алерт на (чат, юзер) не чаще раза в 10 минут

# FR-018 анти-флуд. Повторы одного текста ловятся жестче, чем разные сообщения:
# три копии - типовой спам-burst, а шесть разных сообщений за 10 с бывает и у
# живого человека в горячем споре. Троттлинг не нужен: трекер чистит историю
# ключа после вердикта, поэтому одно срабатывание на серию.
FLOOD_WINDOW_ANY_S = 10.0
FLOOD_MAX_ANY = 6
FLOOD_WINDOW_SAME_S = 120.0
FLOOD_MAX_SAME = 3

LlmClassify = Callable[[str, Signals, str], Awaitable["LlmVerdict | None"]]


class Pipeline:
    def __init__(
        self,
        *,
        storage: Storage,
        gateway: TelegramGateway,
        config: Config,
        banlist_check: BanlistCheck,
        llm_classify: LlmClassify,
        clock: Callable[[], float] = time.time,
        jev_shadow: JevShadow | None = None,
    ):
        self._storage = storage
        self._gw = gateway
        self._config = config
        self._banlist_check = banlist_check
        self._llm_classify = llm_classify
        self._jev_shadow = jev_shadow
        self._clock = clock
        self._last_llm_notice: dict[int, float] = {}
        self._last_veteran_alert: dict[tuple[int, int], float] = {}
        # R2: ключи (chat_id, user_id) с живым _enforce_ban - reconcile их не
        # трогает независимо от возраста intent (один event loop, гонок нет).
        self._inflight: set[tuple[int, int]] = set()
        self._albums = AlbumTracker()
        self._flood = FloodTracker(
            window_any_s=FLOOD_WINDOW_ANY_S,
            max_any=FLOOD_MAX_ANY,
            window_same_s=FLOOD_WINDOW_SAME_S,
            max_same=FLOOD_MAX_SAME,
        )

    async def handle(
        self, msg: IncomingMessage, *, is_privileged: bool, count_clean: bool = True
    ) -> None:
        ticket = None
        if not is_privileged and not msg.is_service:
            ticket = self._storage.begin_approval_check(
                msg.chat_id, msg.user_id, self._config.newcomer_threshold,
                allow_auto_approve=not msg.is_bot,
            )
        blocked = True  # исключение/CancelledError также закрывает группу без approve
        try:
            blocked = await self._handle(msg, is_privileged=is_privileged, count_clean=count_clean)
        finally:
            self._storage.finish_approval_check(ticket, blocked=blocked)

    async def _handle(
        self, msg: IncomingMessage, *, is_privileged: bool, count_clean: bool
    ) -> bool:
        """Прежние решения/effects; bool запрещает auto-approve активной группы."""
        chat = self._storage.get_chat(msg.chat_id)
        if chat is None:
            return False
        gid = msg.media_group_id
        if gid:
            # Альбом: подпись висит только на первой части, остальные приходят
            # пустыми. Судим все части по подписи публикации (ложняк 2026-08-05).
            text = self._albums.remember(
                msg.chat_id, gid, msg.message_id, msg.text, self._clock()
            )
            if text != msg.text:
                msg = dataclasses.replace(msg, text=text)
            if self._albums.is_spam(msg.chat_id, gid):
                # Публикация уже признана спамом - опоздавшую часть просто
                # удаляем: разбирать и отчитываться повторно незачем.
                await self._gw.delete_message(msg.chat_id, msg.message_id)
                return True
        user = self._storage.get_or_create_user(msg.chat_id, msg.user_id)
        # FR-018: флуд-слой ДО LLM. Дешево, детерминированно и работает, когда
        # LLM недоступна (иначе fail-open пропускал всю волну). Правки не
        # считаем новыми сообщениями (как и в счетчике чистых, A-004).
        counts_for_flood = not gid or self._albums.is_first(
            msg.chat_id, gid, msg.message_id, self._clock()
        )
        if not is_privileged and not msg.is_edit and counts_for_flood:
            hit = self._flood.record(msg.chat_id, msg.user_id, msg.text, self._clock(),
                                     message_id=msg.message_id, has_media=msg.has_media)
            if hit is not None:
                await self._handle_flood(msg, chat, hit)
                return True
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
            banlist_check=self._banlist_check,
            llm_classify=self._llm_classify,
            jev_shadow=self._jev_shadow,
        )

        if decision.action == Action.SKIP:
            return False

        if decision.action == Action.LLM_UNAVAILABLE:
            await self._notify_llm_unavailable(chat.chat_id, chat.topic_id)
            return True

        if decision.action == Action.PASS_CLEAN:
            # Edit новичка перепроверяется на спам, но не засчитывается как новое
            # чистое сообщение (A-004): иначе message + N edit -> ложный approve.
            if not count_clean:
                return False
            self._storage.log_event(msg.chat_id, msg.user_id, kind="check")
            if msg.is_bot:
                # FR-015: боты не копят авто-approve - доверие не набирают
                # (спам-бот умеет молчать до атаки), каждое сообщение
                # неодобренного бота проверяется заново. Белый список - /approve.
                return False
            if not msg.text.strip():
                # Сообщение без текста лесенка пропускает не разобравшись (в
                # LLM его не отправляем, см. ladder 4a), поэтому и доверия оно
                # не дает: иначе тремя фото без подписи копится авто-approve, а
                # дальше текст спамера проверяет только узкий hard-фильтр.
                return False
            # FR-030: доверие за альбом начисляется только после чистой
            # подписи; первая часть без текста не расходует этот учет.
            if gid and not self._albums.claim_clean(msg.chat_id, gid):
                return False
            self._storage.count_clean_message(
                msg.chat_id, msg.user_id, self._config.newcomer_threshold
            )
            return False

        # decision.action == Action.BAN.
        # Перечитываем состояние НЕПОСРЕДСТВЕННО перед enforcement: за время
        # LLM (await) админ мог approve/unban (B-002 TOCTOU) или конкурентная
        # ветка уже забанила (B-003 идемпотентность); watch мог включиться.
        fresh_chat = self._storage.get_chat(msg.chat_id)
        fresh_user = self._storage.get_or_create_user(msg.chat_id, msg.user_id)
        if fresh_chat is None or fresh_user.status != UserStatus.NEWCOMER:
            return True
        if gid and not self._albums.claim_report(msg.chat_id, gid):
            # Вердикт по этой публикации уже вынесен: альбом из четырех фото
            # не должен давать четыре отчета.
            return True
        self._storage.log_event(msg.chat_id, msg.user_id, kind="check", layer=decision.layer)
        if fresh_chat.watch:
            await self._watch_detect(msg, fresh_chat.topic_id, decision)
        elif fresh_chat.action == "quarantine":
            # FR-024: мягкий режим - кнопка апелляции вместо мгновенного бана.
            await start_quarantine(self._storage, self._gw, msg.chat_id, msg.user_id,
                                   msg.message_id, decision.reason, clock=self._clock)
        elif fresh_chat.action == "mute":
            await self._enforce_mute(msg, fresh_chat.topic_id, decision)
        else:
            await self._enforce_ban(msg, fresh_chat.topic_id, decision)
        return True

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
        # FR-018: флуд от старожила (угнанный аккаунт, рейд) - алерт с кнопками,
        # НЕ авто-действие: та же политика, что у hard-фильтра для approved.
        if not msg.is_edit:
            hit = self._flood.record(msg.chat_id, msg.user_id, msg.text, self._clock(),
                                     message_id=msg.message_id, has_media=msg.has_media)
            if hit is not None:
                await self._alert_veteran_flood(msg, chat, hit)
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

    async def _alert_veteran_flood(self, msg: IncomingMessage, chat, hit) -> None:
        """Алерт о флуде approved-пользователя (FR-018) - решает человек."""
        self._storage.log_event(msg.chat_id, msg.user_id, kind="flood_alert", layer="flood")
        text = reports.flood_alert(msg, hit.reason, link_message_id=hit.first_message_id)
        buttons = [
            ("Забанить", reports.veteran_ban_cb(msg.chat_id, msg.user_id, msg.message_id)),
            ("Мут", reports.veteran_mute_cb(msg.chat_id, msg.user_id, msg.message_id)),
            ("Игнор", reports.report_ignore_cb(msg.chat_id, msg.user_id)),
        ]
        await self._gw.send_topic_message(chat.topic_id, text, buttons=buttons)

    async def _handle_flood(self, msg: IncomingMessage, chat, hit) -> None:
        """Действие по вердикту флуд-слоя для новичка (FR-018).

        Идем теми же ветками, что и спам-вердикт лесенки: watch - только отчет,
        иначе per-chat действие (мут/бан). Слой в отчете - "флуд", чтобы в
        топике было видно, что сработал дешевый детектор, а не LLM.
        """
        self._storage.log_event(msg.chat_id, msg.user_id, kind="check", layer="flood")
        decision = Decision(action=Action.BAN, layer="flood", reason=hit.reason)
        link = hit.first_message_id or None
        if chat.watch:
            await self._watch_detect(msg, chat.topic_id, decision, link)
        elif chat.action == "quarantine":
            await start_quarantine(self._storage, self._gw, msg.chat_id, msg.user_id,
                                   msg.message_id, decision.reason, clock=self._clock)
        elif chat.action == "mute":
            await self._enforce_mute(msg, chat.topic_id, decision, link)
        else:
            await self._enforce_ban(msg, chat.topic_id, decision, link)

    async def check_join(self, chat_id: int, user_id: int, *, is_bot: bool = False) -> bool:
        """FR-028: True означает попадание, при котором капча не нужна.

        В watch тоже True: отчет заменяет бан, но известному спамеру капчу
        не выдаем. Решение админа approve защищаем как в обычной лесенке.
        """
        chat = self._storage.get_chat(chat_id)
        if chat is None or user_id == self._config.owner_id:
            return False
        user = self._storage.get_or_create_user(chat_id, user_id)
        if user.status == UserStatus.APPROVED:
            return False
        if user.status == UserStatus.BANNED:
            return True
        ticket = self._storage.begin_approval_check(
            chat_id, user_id, self._config.newcomer_threshold, allow_auto_approve=not is_bot
        )
        blocked = True
        try:
            try:
                hit = await self._banlist_check(user_id)
            except Exception:  # noqa: BLE001
                log.exception("бан-листы на входе недоступны (chat=%s, user=%s)", chat_id, user_id)
                return False
            if hit is None or not hit.banned:
                blocked = False
                return False
            # B-002: за время запроса админ мог одобрить участника или включить watch.
            chat = self._storage.get_chat(chat_id)
            if chat is None:
                return False
            user = self._storage.get_or_create_user(chat_id, user_id)
            if user.status == UserStatus.APPROVED:
                return False
            if user.status == UserStatus.BANNED:
                return True
            source = "CAS" if hit.source == "cas" else "lols"
            decision = Decision(Action.BAN, layer=hit.source, reason=f"при входе в чат: в базе {source}")
            # FR-029: сервисное сообщение принадлежит событию, а не спамеру.
            # Его удаляет хендлер после всех проверок, здесь сообщения еще нет.
            msg = IncomingMessage(chat_id=chat_id, user_id=user_id, is_bot=is_bot)
            self._storage.log_event(chat_id, user_id, kind="check", layer=hit.source)
            if chat.watch:
                await self._watch_detect(msg, chat.topic_id, decision)
            else:
                # FR-028 задает бан на входе; action относится к спам-сообщениям.
                await self._enforce_ban(msg, chat.topic_id, decision)
            return True
        finally:
            self._storage.finish_approval_check(ticket, blocked=blocked)

    async def cleanup_service_message(self, chat_id: int, message_id: int) -> None:
        """FR-029: уборка не зависит от watch и не меняет результат детекции."""
        chat = self._storage.get_chat(chat_id)
        if chat is None or not chat.cleanup:
            return
        try:
            if not await self._gw.delete_message(chat_id, message_id):
                log.warning("уборка: не удалось удалить (chat=%s, message=%s)", chat_id, message_id)
        except Exception:  # noqa: BLE001
            log.exception("уборка: сбой удаления (chat=%s, message=%s)", chat_id, message_id)

    async def challenge_captcha(self, chat_id: int, user_id: int, name: str) -> None:
        """FR-023: выдать капчу вошедшему. Сбой не должен ронять обработку."""
        try:
            await captcha_challenge(self._storage, self._gw, chat_id, user_id, name,
                                    clock=self._clock)
        except Exception:  # noqa: BLE001
            log.exception("капча: не удалось выдать (chat=%s, user=%s)", chat_id, user_id)

    async def sweep_quarantines(self) -> None:
        """FR-024: добить просроченные окна апелляции. Отдельный быстрый проход:
        окно 10 с, минутный reconcile его не догонит."""
        try:
            await sweep_quarantines(self._storage, self._gw, now=self._clock())
        except Exception:  # noqa: BLE001
            log.exception("карантин: проход по просроченным сорвался")

    async def run_quarantine_sweeper(self, *, interval_s: float = 3.0,
                                     sleep=asyncio.sleep) -> None:
        """Фоновая задача под карантин: дешевый SELECT раз в несколько секунд."""
        while True:
            await sleep(interval_s)
            try:
                await self.sweep_quarantines()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("карантин: цикл прохода сорвался, продолжаем")

    async def sweep_captchas(self) -> None:
        """FR-023: добить просроченные капчи (зовется из периодического прохода)."""
        try:
            await sweep_expired(self._storage, self._gw, now=self._clock())
        except Exception:  # noqa: BLE001
            log.exception("капча: проход по просроченным сорвался")

    async def alert_bot_added(
        self, chat_id: int, adder_name: str, adder_id: int, bots, *, adder_is_admin: bool = False
    ) -> None:
        """FR-016: алерт на ЛЮБОГО вошедшего в чат бота.

        Момент добавления - самая ранняя точка детекта бот-спама (инцидент
        2026-07-24), а добавивший - кандидат на ручной бан. Уведомляем и когда
        добавил админ (решение dwl 2026-07-30): бот получает доступ к переписке
        чата, поэтому его появление - событие безопасности само по себе, роль
        добавившего идет в текст сигналом. Только алерт с кнопками, не
        авто-действие: легитимный utility-бот - валидный кейс.
        """
        chat = self._storage.get_chat(chat_id)
        if chat is None:
            return
        for b in bots:
            self._storage.log_event(chat_id, b.id, kind="bot_added")
            text = reports.bot_added_alert(
                adder_name,
                adder_id,
                getattr(b, "full_name", "") or "",
                b.username,
                b.id,
                adder_is_admin=adder_is_admin,
            )
            buttons = [
                ("Забанить бота", reports.report_ban_cb(chat_id, b.id)),
                ("Игнор", reports.report_ignore_cb(chat_id, b.id)),
            ]
            await self._gw.send_topic_message(chat.topic_id, text, buttons=buttons)

    async def _delete_message_or_album(self, msg) -> None:
        """Удалить сообщение, а для альбома - все его известные части.

        Иначе из публикации в четыре фото исчезает одно, а реклама остается.
        Пометка spam нужна опоздавшим частям: они удаляются на входе.
        """
        if not msg.message_id:
            return  # FR-028: бан на входе происходит до первого сообщения.
        ids = [msg.message_id]
        if msg.media_group_id:
            self._albums.mark_spam(msg.chat_id, msg.media_group_id)
            ids = self._albums.message_ids(msg.chat_id, msg.media_group_id) or ids
        for mid in ids:
            await self._gw.delete_message(msg.chat_id, mid)

    async def _enforce_mute(self, msg, topic_id, decision, link_message_id=None) -> None:
        """Auto-mute (действие чата "mute"): удалить + замутить вместо бана.

        Без intent-механики намеренно: статус остаётся NEWCOMER, поэтому
        сорвавшийся мут (сбой/краш) самоизлечивается - следующее сообщение
        спамера снова детектится и мут повторяется. Эскалация - кнопкой
        "Забанить" в отчёте.
        """
        # codex-HIGH: атомарный claim через оптимистичный set_muted ДО await -
        # конкурентное второе спам-сообщение того же юзера видит muted и выходит
        # (один event loop, между проверкой и записью нет await). Заодно закрывает
        # crash-окно "restrict прошёл, а set_muted не успел": с оптимистичным
        # порядком БД становится консистентной ДО сетевого вызова, при сорванном
        # restrict мут повторится на следующем сообщении (юзер писать может).
        if self._storage.is_muted(msg.chat_id, msg.user_id):
            return
        self._storage.set_muted(msg.chat_id, msg.user_id, True)
        await self._delete_message_or_album(msg)
        ok = await self._gw.mute_member(msg.chat_id, msg.user_id)
        if not ok:
            self._storage.set_muted(msg.chat_id, msg.user_id, False)  # откат claim
            await self._gw.send_notice(
                topic_id, f"Не удалось замутить {msg.user_id}: у бота нет прав в чате."
            )
            return
        # codex-MEDIUM: за время сетевого restrict админ мог approve - approved
        # не должен остаться в бессрочном муте. Компенсируем размутом.
        if self._storage.get_or_create_user(msg.chat_id, msg.user_id).status == UserStatus.APPROVED:
            self._storage.set_muted(msg.chat_id, msg.user_id, False)
            await self._gw.unmute_member(msg.chat_id, msg.user_id)
            await self._gw.send_notice(
                topic_id,
                f"Мут id={msg.user_id} снят: админ одобрил пользователя во время мута.",
            )
            return
        self._storage.log_event(msg.chat_id, msg.user_id, kind="mute", layer=decision.layer)
        text = reports.mute_action_report(msg, decision.layer, decision.reason,
                                          link_message_id=link_message_id)
        buttons = [
            ("Размутить", reports.unmute_cb(msg.chat_id, msg.user_id)),
            ("Забанить", reports.report_ban_cb(msg.chat_id, msg.user_id)),
        ]
        sent = await self._gw.send_topic_message(topic_id, text, buttons=buttons)
        if not sent:
            # codex-HIGH: тихий бессрочный мут без кнопки - fallback-нотис.
            await self._gw.send_notice(
                topic_id,
                f"id={msg.user_id} замучен, но отчёт с кнопками не доставлен - "
                f"/unmute {msg.user_id} для размута.",
            )

    async def _watch_detect(self, msg, topic_id, decision, link_message_id=None) -> None:
        self._storage.log_event(msg.chat_id, msg.user_id, kind="watch_detect", layer=decision.layer)
        text = reports.ban_report(msg, decision.layer, decision.reason, watch=True,
                                  link_message_id=link_message_id)
        await self._gw.send_report(topic_id, text, unban_target=None)

    async def _enforce_ban(self, msg, topic_id, decision, link_message_id=None) -> None:
        # B-006 + B-003: атомарно столбим durable-намерение ДО Telegram-бана.
        # Если упадём между Telegram-баном и записью статуса, намерение переживёт
        # рестарт (reconcile_pending_bans). Одновременно это замок идемпотентности:
        # конкурентная ветка того же новичка получит False и не забанит повторно.
        if not self._storage.claim_ban_intent(
            msg.chat_id, msg.user_id, decision.layer, decision.reason, msg.message_id
        ):
            return
        key = (msg.chat_id, msg.user_id)
        self._inflight.add(key)
        try:
            await self._enforce_ban_claimed(msg, topic_id, decision, link_message_id)
        finally:
            self._inflight.discard(key)

    async def _enforce_ban_claimed(self, msg, topic_id, decision, link_message_id=None) -> None:
        await self._delete_message_or_album(msg)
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
            # R1 (B2): Telegram-бан УЖЕ случился, а решение админа - approved.
            # Компенсируем: снимаем Telegram-бан, честный нотис. Ghost-ban закрыт.
            self._storage.clear_ban_intent(msg.chat_id, msg.user_id)
            await self._compensate_unban(msg.chat_id, msg.user_id, topic_id)
            return
        self._storage.log_event(msg.chat_id, msg.user_id, kind="ban", layer=decision.layer)
        # R4: intent снимаем только после доставленного отчёта - иначе кнопка
        # разбана потеряна; недоставленный отчёт дошлёт runtime-reconcile.
        text = reports.ban_report(msg, decision.layer, decision.reason, watch=False,
                                  link_message_id=link_message_id)
        sent = await self._gw.send_report(topic_id, text, unban_target=(msg.chat_id, msg.user_id))
        if sent:
            self._storage.clear_ban_intent(msg.chat_id, msg.user_id)
        # FR-022: автовердикт - не приговор для соседних чатов, там мут.
        await self._propagate(msg.chat_id, msg.user_id, topic_id, manual=False)

    async def _propagate(self, chat_id: int, user_id: int, topic_id: int, *,
                         manual: bool) -> None:
        """Кросс-чатовая реакция + сводка в топик исходного чата (FR-022).

        Сбой здесь не должен ронять обработку сообщения: бан в своем чате уже
        применен, соседние чаты - бонус.
        """
        try:
            res = await propagate_ban(self._storage, self._gw, origin_chat_id=chat_id,
                                      user_id=user_id, manual=manual)
        except Exception:  # noqa: BLE001
            log.exception("кросс-чатовая реакция сорвалась (chat=%s, user=%s)", chat_id, user_id)
            return
        summary = reports.cross_chat_summary(res.acted, res.notified, res.failed)
        if summary:
            await self._gw.send_notice(topic_id, summary)

    async def _compensate_unban(self, chat_id: int, user_id: int, topic_id: int) -> None:
        """Снять Telegram-бан после конкурентного approve админа (R1).

        codex: упавший компенсирующий unban не должен врать "бан отменён" -
        честно просим разбанить вручную (/unban доступен).
        """
        ok = await self._gw.unban_member(chat_id, user_id)
        if ok:
            await self._gw.send_notice(
                topic_id,
                f"Бан id={user_id} снят: админ одобрил пользователя во время бана.",
            )
        else:
            await self._gw.send_notice(
                topic_id,
                f"Админ одобрил id={user_id}, но снять Telegram-бан не удалось - "
                f"разбаньте вручную: /unban {user_id}.",
            )

    async def reconcile_pending_bans(self, *, min_age_s: float = 0) -> None:
        """Добить незавершённые баны (B-006): бан -> статус/лог -> отчёт -> снятие.

        min_age_s (R2) - grace-окно: runtime-проход берёт только intent старше
        порога, чтобы не воевать с in-flight `_enforce_ban` (двойной бан/отчёт).
        Стартовый reconcile (до polling) зовётся без grace - живых enforce нет.
        """
        older_than = self._clock() - min_age_s if min_age_s > 0 else None
        for intent in self._storage.list_ban_intents(older_than_ts=older_than):
            key = (intent.chat_id, intent.user_id)
            if key in self._inflight:
                # R2: живой _enforce_ban сам доведёт этот intent - не воюем
                # (429-ретраи могут держать enforce дольше grace-окна).
                continue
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
            # R3 (B6a): сверка native-статуса - уже kicked означает, что Telegram-
            # бан состоялся (крах случился после ban_member): не баним повторно,
            # только финализируем. Остаточный принятый кейс: native-unban при
            # незавершённом intent неотличим от "бан не прошёл" (Bot API не даёт
            # истории) - такой юзер будет добанен; восстановимо кнопкой разбана.
            native = await self._gw.get_member_status(intent.chat_id, intent.user_id)
            if native != "kicked":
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
            # codex-HIGH: за время сетевых await админ мог approve - перечитываем
            # статус и финализируем через mark_banned (approved не затирается);
            # False -> возможный re-ban компенсируем разбаном (как R1).
            fresh = self._storage.get_or_create_user(intent.chat_id, intent.user_id)
            if fresh.status == UserStatus.APPROVED or (
                fresh.status != UserStatus.BANNED
                and not self._storage.mark_banned(intent.chat_id, intent.user_id)
            ):
                self._storage.clear_ban_intent(intent.chat_id, intent.user_id)
                await self._compensate_unban(intent.chat_id, intent.user_id, chat.topic_id)
                continue
            if fresh.status != UserStatus.BANNED:
                # mark_banned выше уже записал BANNED - логируем один раз.
                self._storage.log_event(
                    intent.chat_id, intent.user_id, kind="ban", layer=intent.layer
                )
            # R4-TTL (codex-HIGH): вечно недоставляемый отчёт (умер топик) не
            # должен делать intent бессмертным - бан уже enforced, после TTL
            # сдаёмся на отчёте с громким логом и снимаем intent.
            if self._clock() - intent.ts > INTENT_REPORT_TTL_S:
                log.error(
                    "Отчёт о бане не доставлен за TTL, сдаюсь (chat=%s, user=%s)",
                    intent.chat_id, intent.user_id,
                )
                self._storage.clear_ban_intent(intent.chat_id, intent.user_id)
                continue
            # B-006b + R4: полноценный отчёт с кнопкой разбана; intent снимаем
            # только после доставки - иначе кнопка потеряна (доставит след. проход).
            # Принято (at-least-once): крах между доставкой и снятием intent даёт
            # ДУБЛЬ отчёта после рестарта - лучше дубль, чем потерянная кнопка.
            text = reports.reconcile_ban_report(intent)
            sent = await self._gw.send_report(
                chat.topic_id, text, unban_target=(intent.chat_id, intent.user_id)
            )
            if sent:
                self._storage.clear_ban_intent(intent.chat_id, intent.user_id)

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
                await self.sweep_captchas()
                await self.reconcile_pending_bans(min_age_s=RECONCILE_GRACE_S)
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

import asyncio

import pytest

from spamogon.config import Config
from spamogon.detection.llm import LlmVerdict
from spamogon.gateway import BanOutcome
from spamogon.models import IncomingMessage, UserStatus
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway, cas_result, ham, llm_down, spam

CFG = Config(
    bot_token="t",
    admin_chat_id=-500,
    owner_id=1,
    llm_base_url="http://llm",
    llm_model="m",
    llm_token="k",
    newcomer_threshold=3,
)


def make(storage, gateway, cas=None, llm=None, clock=None):
    return Pipeline(
        storage=storage,
        gateway=gateway,
        config=CFG,
        banlist_check=cas or cas_result(False),
        llm_classify=llm or ham(),
        clock=clock or (lambda: 1000.0),
    )


def msg(**kw):
    base = dict(chat_id=-100, user_id=555, message_id=9, text="привет", author_name="Вася")
    base.update(kw)
    return IncomingMessage(**base)


@pytest.fixture
def chat(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Чат")
    return storage.get_chat(-100)


async def test_message_in_unknown_chat_ignored(storage):
    gw = FakeGateway()
    await make(storage, gw).handle(msg(chat_id=-999), is_privileged=False)
    assert gw.reports == [] and gw.banned == []


async def test_privileged_message_no_effects(storage, chat):
    gw = FakeGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=True)
    assert gw.banned == []
    assert storage.stats(-100, now=1000)["all"]["checked"] == 0


async def test_clean_message_counts_and_logs_check(storage, chat):
    gw = FakeGateway()
    await make(storage, gw, llm=ham()).handle(msg(), is_privileged=False)
    assert storage.get_or_create_user(-100, 555).msg_count == 1
    assert storage.stats(-100, now=1000)["all"]["checked"] == 1
    assert gw.banned == []


async def test_third_clean_message_approves(storage, chat):
    pipe = make(storage, gw := FakeGateway(), llm=ham())
    for _ in range(3):
        await pipe.handle(msg(), is_privileged=False)
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED


async def test_cas_spam_bans_and_reports(storage, chat):
    gw = FakeGateway()
    await make(storage, gw, cas=cas_result(True)).handle(msg(), is_privileged=False)
    assert gw.deleted == [(-100, 9)]
    assert gw.banned == [(-100, 555)]
    assert storage.get_or_create_user(-100, 555).status == UserStatus.BANNED
    s = storage.stats(-100, now=1000)["all"]
    assert s["bans"] == 1 and s["bans_cas"] == 1
    rep = gw.reports[0]
    assert rep["topic_id"] == 7
    assert rep["unban_target"] == (-100, 555)
    assert "CAS" in rep["text"]


async def test_llm_spam_bans_layer_llm(storage, chat):
    gw = FakeGateway()
    await make(storage, gw, llm=spam("казино")).handle(msg(), is_privileged=False)
    assert gw.banned == [(-100, 555)]
    assert storage.stats(-100, now=1000)["all"]["bans_llm"] == 1
    assert "казино" in gw.reports[0]["text"]


async def test_ban_failure_sends_error_notice_no_ban_event(storage, chat):
    gw = FakeGateway(ban_ok=False)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.notices  # отчет об ошибке прав в топик (FR-004)
    assert storage.stats(-100, now=1000)["all"]["bans"] == 0
    assert storage.get_or_create_user(-100, 555).status != UserStatus.BANNED


async def test_watch_mode_reports_without_action(storage, chat):
    storage.set_watch(-100, True)
    gw = FakeGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.banned == [] and gw.deleted == []
    assert gw.reports[0]["unban_target"] is None
    assert "watch" in gw.reports[0]["text"].lower()
    s = storage.stats(-100, now=1000)["all"]
    assert s["watch_detects"] == 1 and s["bans"] == 0


async def test_ban_skipped_if_user_approved_during_llm(storage, chat):
    # B2 TOCTOU: админ одобрил новичка, пока шла LLM-проверка - не банить.
    gw = FakeGateway()

    async def llm(text, signals, prompt):
        storage.approve_user(-100, 555)
        return LlmVerdict(True, "spam")

    await make(storage, gw, llm=llm).handle(msg(), is_privileged=False)
    assert gw.banned == [] and gw.deleted == []
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED


async def test_watch_reread_before_enforcement(storage, chat):
    # B2 TOCTOU: watch включили за время LLM - отчет вместо бана.
    gw = FakeGateway()

    async def llm(text, signals, prompt):
        storage.set_watch(-100, True)
        return LlmVerdict(True, "spam")

    await make(storage, gw, llm=llm).handle(msg(), is_privileged=False)
    assert gw.banned == [] and gw.deleted == []
    assert gw.reports and gw.reports[0]["unban_target"] is None
    assert "watch" in gw.reports[0]["text"].lower()


async def test_concurrent_spam_updates_ban_once(storage, chat):
    # B3: два spam-апдейта одного новичка -> один бан/отчет (идемпотентность).
    gw = FakeGateway()
    gate = asyncio.Event()
    arrived = {"n": 0}

    async def llm(text, signals, prompt):
        arrived["n"] += 1
        if arrived["n"] >= 2:
            gate.set()
        await gate.wait()  # обе ветки проходят newcomer-гейт до enforcement
        return LlmVerdict(True, "spam")

    pipe = make(storage, gw, llm=llm)
    await asyncio.gather(
        pipe.handle(msg(message_id=1), is_privileged=False),
        pipe.handle(msg(message_id=2), is_privileged=False),
    )
    assert gw.banned == [(-100, 555)]
    assert len(gw.reports) == 1
    assert storage.stats(-100, now=1000)["all"]["bans"] == 1


async def test_concurrent_ban_once_even_when_gateway_yields(storage, chat):
    # B3 (робастность): с реальным gateway ban_member уходит в сеть (await) между
    # перечиткой статуса и записью BANNED. Два апдейта не должны дать двойной бан.
    class YieldingGateway(FakeGateway):
        async def ban_member(self, chat_id, user_id):
            await asyncio.sleep(0)  # имитируем сетевой await
            return await super().ban_member(chat_id, user_id)

    gw = YieldingGateway()
    gate = asyncio.Event()
    arrived = {"n": 0}

    async def llm(text, signals, prompt):
        arrived["n"] += 1
        if arrived["n"] >= 2:
            gate.set()
        await gate.wait()
        return LlmVerdict(True, "spam")

    pipe = make(storage, gw, llm=llm)
    await asyncio.gather(
        pipe.handle(msg(message_id=1), is_privileged=False),
        pipe.handle(msg(message_id=2), is_privileged=False),
    )
    assert gw.banned == [(-100, 555)]
    assert storage.stats(-100, now=1000)["all"]["bans"] == 1


async def test_enforce_ban_leaves_no_intent(storage, chat):
    # B6: успешный бан не оставляет висящих durable-намерений.
    gw = FakeGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.banned == [(-100, 555)]
    assert storage.list_ban_intents() == []


async def test_failed_ban_clears_intent_no_shadow(storage, chat):
    # B6: если Telegram-бан не удался, намерение снимается (нет теневого следа).
    gw = FakeGateway(ban_ok=False)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert storage.list_ban_intents() == []


async def test_reconcile_finalizes_shadow_ban(storage, chat):
    # B6: краш между Telegram-баном и записью БД -> reconcile добивает бан.
    gw = FakeGateway()
    pipe = make(storage, gw)
    # эмулируем состояние после падения: намерение есть, статус не финализирован
    storage.record_ban_intent(-100, 555, layer="llm", reason="казино", message_id=9)
    await pipe.reconcile_pending_bans()
    assert gw.banned == [(-100, 555)]
    assert storage.get_or_create_user(-100, 555).status == UserStatus.BANNED
    assert storage.stats(-100, now=1000)["all"]["bans"] == 1
    assert storage.list_ban_intents() == []


async def test_reconcile_drops_intent_for_unknown_chat(storage):
    # B6: намерение для отвязанного чата не финализируется, а снимается.
    gw = FakeGateway()
    pipe = make(storage, gw)
    storage.record_ban_intent(-777, 555, layer="cas", reason="x", message_id=1)
    await pipe.reconcile_pending_bans()
    assert gw.banned == []
    assert storage.list_ban_intents() == []


async def test_flood_keeps_intent_and_no_false_no_rights(storage, chat):
    # B4: серия 429 (flood) на бане - НЕ потеря прав. Намерение остаётся (reconcile
    # добьёт), ложного «нет прав» в топик не шлём, статус не финализируется.
    gw = FakeGateway(ban_outcome=BanOutcome.FLOOD)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.banned == [(-100, 555)]  # попытка была
    assert gw.notices == []  # НЕ «нет прав»
    assert storage.list_ban_intents()  # намерение живо для reconcile
    assert storage.get_or_create_user(-100, 555).status != UserStatus.BANNED
    assert storage.stats(-100, now=1000)["all"]["bans"] == 0


async def test_forbidden_ban_clears_intent_and_notifies(storage, chat):
    # B4 (контроль): устойчивый отказ (нет прав) по-прежнему снимает намерение и
    # честно сообщает - flood-ветка не должна маскировать реальную потерю прав.
    gw = FakeGateway(ban_outcome=BanOutcome.FORBIDDEN)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.notices  # «нет прав»
    assert storage.list_ban_intents() == []


async def test_ban_not_written_if_approved_during_enforcement(storage, chat):
    # B2 TOCTOU: админ approve во время сетевого ban_member - BANNED НЕ пишем,
    # уважаем approved. Бан в Telegram уже случился, но БД отражает решение админа.
    class ApprovingGateway(FakeGateway):
        async def ban_member(self, chat_id, user_id):
            storage.approve_user(chat_id, user_id)  # админ approve в момент бана
            return await super().ban_member(chat_id, user_id)

    gw = ApprovingGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.banned == [(-100, 555)]  # сетевой бан ушёл
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED
    assert storage.stats(-100, now=1000)["all"]["bans"] == 0  # ban-событие не логируем
    assert storage.list_ban_intents() == []  # намерение снято


async def test_reconcile_skips_reban_when_admin_approved(storage, chat):
    # B6a: intent завис после краха, но админ вручную approve. reconcile НЕ банит
    # повторно, только снимает устаревшее намерение.
    gw = FakeGateway()
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="llm", reason="казино", message_id=9)
    storage.approve_user(-100, 555)
    await pipe.reconcile_pending_bans()
    assert gw.banned == []  # повторного бана нет
    assert storage.list_ban_intents() == []
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED


async def test_reconcile_flood_keeps_intent(storage, chat):
    # B4 на пути reconcile: flood не снимает намерение - добьём на следующем проходе.
    gw = FakeGateway(ban_outcome=BanOutcome.FLOOD)
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="cas", reason="x", message_id=1)
    await pipe.reconcile_pending_bans()
    assert storage.list_ban_intents()  # намерение живо
    assert gw.notices == []  # без ложного «нет прав»


async def test_reconcile_sends_full_report_with_unban_button(storage, chat):
    # B6b: reconcile-путь шлёт полноценный send_report с кнопкой разбана, а не
    # голый notice - админ получает ту же кнопку разбана.
    gw = FakeGateway()
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="llm", reason="казино", message_id=9)
    await pipe.reconcile_pending_bans()
    assert gw.banned == [(-100, 555)]
    assert gw.reports and gw.reports[-1]["unban_target"] == (-100, 555)
    assert "казино" in gw.reports[-1]["text"]


async def test_periodic_reconcile_finishes_hung_intent(storage, chat):
    # B4+B6b: зависшее намерение (бан упал из-за flood/краха, но рестарта не было)
    # добивается фоновой периодической задачей БЕЗ рестарта: Telegram-бан,
    # полный отчёт с кнопкой разбана, снятие намерения.
    gw = FakeGateway()
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="llm", reason="казино", message_id=9, ts=0)

    calls = {"n": 0}

    async def fake_sleep(_):
        calls["n"] += 1
        if calls["n"] > 1:
            raise asyncio.CancelledError  # останавливаем цикл после одного прохода

    with pytest.raises(asyncio.CancelledError):
        await pipe.run_periodic_reconcile(interval_s=60, sleep=fake_sleep)

    assert gw.banned == [(-100, 555)]
    assert gw.reports and gw.reports[-1]["unban_target"] == (-100, 555)
    assert "казино" in gw.reports[-1]["text"]
    assert storage.list_ban_intents() == []


async def test_periodic_reconcile_survives_reconcile_error(storage, chat):
    # Фоновая задача не должна умирать от разовой ошибки прохода - иначе один сбой
    # навсегда останавливает добивание банов. Ошибка глотается, цикл продолжается.
    class BoomOnceGateway(FakeGateway):
        async def ban_member(self, chat_id, user_id):
            self.banned.append((chat_id, user_id))
            if len(self.banned) == 1:
                raise RuntimeError("сеть моргнула")
            return BanOutcome.OK

    gw = BoomOnceGateway()
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="cas", reason="x", message_id=1, ts=0)

    calls = {"n": 0}

    async def fake_sleep(_):
        calls["n"] += 1
        if calls["n"] > 2:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await pipe.run_periodic_reconcile(interval_s=60, sleep=fake_sleep)

    # первый проход упал в ban_member, второй добил намерение
    assert storage.list_ban_intents() == []


async def test_llm_unavailable_notice_throttled(storage, chat):
    now = {"t": 1000.0}
    gw = FakeGateway()
    pipe = make(storage, gw, llm=llm_down(), clock=lambda: now["t"])
    await pipe.handle(msg(user_id=1), is_privileged=False)
    await pipe.handle(msg(user_id=2), is_privileged=False)  # в пределах окна - подавлено
    assert len(gw.notices) == 1
    assert storage.get_or_create_user(-100, 1).status != UserStatus.BANNED  # fail-open
    now["t"] += 10_000
    await pipe.handle(msg(user_id=3), is_privileged=False)  # окно прошло
    assert len(gw.notices) == 2


# --- always-on hard-фильтр для старожилов (handle_veteran) ------------------


def approve(storage, chat_id=-100, user_id=555):
    storage.get_or_create_user(chat_id, user_id)
    storage.approve_user(chat_id, user_id)


async def test_veteran_hard_hit_sends_alert_with_buttons(storage, chat):
    gw = FakeGateway()
    approve(storage)
    await make(storage, gw).handle_veteran(
        msg(text="лучшее казино рунета"), is_privileged=False
    )
    # алерт: форвард-доказательство + сообщение с кнопками бан/игнор; никаких банов
    assert gw.banned == [] and gw.deleted == []
    assert len(gw.forwards) == 1
    alert = gw.topic_messages[-1]
    assert alert["topic_id"] == 7
    assert "казино" in alert["text"]
    labels = [b[0] for b in alert["buttons"]]
    assert labels == ["Забанить", "Мут", "Игнор"]
    cbs = [b[1] for b in alert["buttons"]]
    assert cbs == ["hban:-100:555:9", "hmut:-100:555:9", "rign:-100:555"]


async def test_veteran_clean_message_silent(storage, chat):
    gw = FakeGateway()
    approve(storage)
    await make(storage, gw).handle_veteran(msg(text="как настроить подписку?"), is_privileged=False)
    assert gw.topic_messages == [] and gw.forwards == []


async def test_veteran_privileged_not_checked(storage, chat):
    gw = FakeGateway()
    approve(storage)
    await make(storage, gw).handle_veteran(
        msg(text="обсудим казино в контексте новостей"), is_privileged=True
    )
    assert gw.topic_messages == [] and gw.forwards == []


async def test_veteran_unknown_chat_ignored(storage):
    gw = FakeGateway()
    await make(storage, gw).handle_veteran(
        msg(chat_id=-999, text="казино"), is_privileged=False
    )
    assert gw.topic_messages == []


async def test_veteran_alert_throttled_per_user(storage, chat):
    now = {"t": 1000.0}
    gw = FakeGateway()
    approve(storage)
    pipe = make(storage, gw, clock=lambda: now["t"])
    await pipe.handle_veteran(msg(text="казино раз"), is_privileged=False)
    await pipe.handle_veteran(msg(text="казино два"), is_privileged=False)  # в окне - тихо
    assert len(gw.topic_messages) == 1
    # другой юзер троттлингом не задет
    approve(storage, user_id=777)
    await pipe.handle_veteran(msg(user_id=777, text="казино три"), is_privileged=False)
    assert len(gw.topic_messages) == 2
    # окно вышло - алерт снова уходит
    now["t"] += 601
    await pipe.handle_veteran(msg(text="казино четыре"), is_privileged=False)
    assert len(gw.topic_messages) == 3


async def test_veteran_media_caption_checked(storage, chat):
    gw = FakeGateway()
    approve(storage)
    await make(storage, gw).handle_veteran(
        msg(text="казино в подписи к фото", has_media=True), is_privileged=False
    )
    assert len(gw.topic_messages) == 1


async def test_veteran_alert_send_failure_does_not_charge_throttle(storage, chat):
    # C-codex: окно списывалось ДО доставки - при отказе send алерт терялся,
    # а юзер "замолкал" на 600с. Теперь неуспех отправки откатывает окно
    # и не пишет hard_alert в события.
    now = {"t": 1000.0}
    gw = FakeGateway(topic_ok=False)
    approve(storage)
    pipe = make(storage, gw, clock=lambda: now["t"])
    await pipe.handle_veteran(msg(text="казино раз"), is_privileged=False)
    assert len(gw.topic_messages) == 1  # попытка была, но неуспешная
    assert storage.stats(-100, now=1000)["all"].get("hard_alerts", 0) == 0
    # доставка починилась - следующий хит сразу алертит, без ожидания окна
    gw.topic_ok = True
    now["t"] += 1
    await pipe.handle_veteran(msg(text="казино два"), is_privileged=False)
    assert len(gw.topic_messages) == 2


async def test_llm_receives_topic_in_signals_not_system_prompt(storage, chat):
    # Прокидка имени топика в LLM: нюансы "что норм в этом топике" разруливает
    # модель. codex: имя топика - недоверенный ввод (могут переименовать), ему
    # не место в system prompt - едет в Signals (user-часть, данные).
    seen = {}

    async def llm(text, signals, system_prompt):
        seen["signals"] = signals
        seen["prompt"] = system_prompt
        from spamogon.detection.llm import LlmVerdict
        return LlmVerdict(False, "")

    gw = FakeGateway()
    await make(storage, gw, llm=llm).handle(
        msg(topic_name="Барахолка"), is_privileged=False
    )
    assert seen["signals"].topic_name == "Барахолка"
    assert "Барахолка" not in seen["prompt"]


async def test_llm_no_topic_signal_when_absent(storage, chat):
    seen = {}

    async def llm(text, signals, system_prompt):
        seen["signals"] = signals
        from spamogon.detection.llm import LlmVerdict
        return LlmVerdict(False, "")

    gw = FakeGateway()
    await make(storage, gw, llm=llm).handle(msg(), is_privileged=False)
    assert seen["signals"].topic_name is None


# --- этап-2: надежность (R1-R4) ---------------------------------------------


class ApproveDuringBanGateway(FakeGateway):
    """Во время сетевого ban_member админ жмет approve - гонка B2."""

    def __init__(self, storage):
        super().__init__()
        self._storage = storage

    async def ban_member(self, chat_id, user_id):
        self._storage.approve_user(chat_id, user_id)  # админ успел в окно гонки
        return await super().ban_member(chat_id, user_id)


async def test_ghost_ban_compensated_by_unban(storage, chat):
    # R1 (B2): mark_banned провалился (approve в гонке) - Telegram-бан уже
    # случился. Компенсация: unban + нотис, статус approved уважен.
    gw = ApproveDuringBanGateway(storage)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.banned == [(-100, 555)]
    assert gw.unbanned == [(-100, 555)]  # компенсирующий разбан
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED
    assert storage.list_ban_intents() == []
    assert any("одобрил" in n["text"] for n in gw.notices + gw.topic_messages)


async def test_runtime_reconcile_skips_fresh_intents(storage, chat):
    # R2: свежий intent - вероятно in-flight enforce; runtime-проход не трогает.
    gw = FakeGateway()
    pipe = make(storage, gw, clock=lambda: 1000.0)
    storage.record_ban_intent(-100, 555, layer="llm", reason="x", message_id=1, ts=990.0)
    await pipe.reconcile_pending_bans(min_age_s=120)
    assert gw.banned == []
    assert len(storage.list_ban_intents()) == 1  # оставлен на потом


async def test_runtime_reconcile_processes_old_intents(storage, chat):
    gw = FakeGateway()
    pipe = make(storage, gw, clock=lambda: 1000.0)
    storage.record_ban_intent(-100, 555, layer="llm", reason="x", message_id=1, ts=800.0)
    await pipe.reconcile_pending_bans(min_age_s=120)
    assert gw.banned == [(-100, 555)]
    assert storage.list_ban_intents() == []


async def test_reconcile_skips_telegram_ban_when_already_kicked(storage, chat):
    # R3 (B6a): юзер уже kicked в Telegram - re-ban не зовем, только финализация.
    gw = FakeGateway()
    gw.member_status = {(-100, 555): "kicked"}
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="cas", reason="x", message_id=1, ts=0)
    await pipe.reconcile_pending_bans()
    assert gw.banned == []  # повторного бана нет
    assert storage.get_or_create_user(-100, 555).status == UserStatus.BANNED
    assert storage.list_ban_intents() == []
    assert len(gw.reports) == 1  # отчет с кнопкой разбана дошел


async def test_reconcile_keeps_intent_until_report_delivered(storage, chat):
    # R4: intent снимается только после успешной доставки отчета.
    gw = FakeGateway(topic_ok=False)
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="llm", reason="x", message_id=1, ts=0)
    await pipe.reconcile_pending_bans()
    assert storage.get_or_create_user(-100, 555).status == UserStatus.BANNED
    assert len(storage.list_ban_intents()) == 1  # отчет не дошел - intent жив
    gw.topic_ok = True
    await pipe.reconcile_pending_bans()
    assert storage.list_ban_intents() == []
    # бан-событие не задвоилось при повторном проходе
    assert storage.stats(-100, now=10_000)["all"]["bans"] == 1


async def test_enforce_keeps_intent_when_report_fails(storage, chat):
    # R4 (enforce-путь): упавший отчет оставляет intent - reconcile дошлет.
    gw = FakeGateway(topic_ok=False)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert storage.get_or_create_user(-100, 555).status == UserStatus.BANNED
    assert len(storage.list_ban_intents()) == 1


# --- фиксы находок adversarial stage2 ---------------------------------------


async def test_ghost_ban_compensation_failure_is_honest(storage, chat):
    # R1-fix: упавший компенсирующий unban не врет "бан отменен" - честно просит
    # разбанить вручную.
    gw = ApproveDuringBanGateway(storage)
    gw.unban_ok = False
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    texts = " ".join(n["text"] for n in gw.notices + gw.topic_messages)
    assert "вручную" in texts
    assert "отменён" not in texts and "отменен" not in texts


class ApproveDuringReconcileBanGateway(FakeGateway):
    """Админ жмет approve, пока reconcile ходит в сеть за ban_member."""

    def __init__(self, storage):
        super().__init__()
        self._storage = storage

    async def ban_member(self, chat_id, user_id):
        self._storage.approve_user(chat_id, user_id)
        return await super().ban_member(chat_id, user_id)


async def test_reconcile_respects_concurrent_approve(storage, chat):
    # R3/R4-fix: свежая перечитка статуса после сетевых await - конкурентный
    # approve не затирается, re-ban компенсируется.
    gw = ApproveDuringReconcileBanGateway(storage)
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="llm", reason="x", message_id=1, ts=0)
    await pipe.reconcile_pending_bans()
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED
    assert gw.unbanned == [(-100, 555)]  # компенсация re-ban
    assert storage.list_ban_intents() == []


async def test_report_retry_gives_up_after_ttl(storage, chat):
    # R4-fix: недоставляемый отчет (топик умер) не делает intent бессмертным -
    # после TTL ретраи отчета прекращаются, intent снимается с громким логом.
    gw = FakeGateway(topic_ok=False)
    pipe = make(storage, gw, clock=lambda: 1_000_000.0)
    storage.record_ban_intent(-100, 555, layer="llm", reason="x", message_id=1, ts=0)
    await pipe.reconcile_pending_bans()
    # бан финализирован, но отчет не доставлен и TTL истек - intent снят
    assert storage.get_or_create_user(-100, 555).status == UserStatus.BANNED
    assert storage.list_ban_intents() == []


async def test_reconcile_skips_inflight_enforce(storage, chat):
    # R2-fix: intent, который прямо сейчас ведет живой _enforce_ban, reconcile
    # не трогает независимо от возраста (in-flight guard в одном event loop).
    gw = FakeGateway()
    pipe = make(storage, gw)
    storage.record_ban_intent(-100, 555, layer="llm", reason="x", message_id=1, ts=0)
    pipe._inflight.add((-100, 555))
    await pipe.reconcile_pending_bans()
    assert gw.banned == []
    assert len(storage.list_ban_intents()) == 1


# --- auto-mute: per-chat действие mute вместо бана --------------------------


async def test_mute_action_mutes_instead_of_ban(storage, chat):
    storage.set_action(-100, "mute")
    gw = FakeGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.deleted == [(-100, 9)]
    assert gw.muted == [(-100, 555)]
    assert gw.banned == []
    assert storage.is_muted(-100, 555) is True
    # статус остается newcomer: сорвавшийся мут самоизлечится на след. сообщении
    assert storage.get_or_create_user(-100, 555).status == UserStatus.NEWCOMER
    rep = gw.topic_messages[-1]
    labels = [b[0] for b in rep["buttons"]]
    assert labels == ["Размутить", "Забанить"]


async def test_mute_action_failure_honest_notice(storage, chat):
    storage.set_action(-100, "mute")
    gw = FakeGateway()
    gw.mute_ok = False
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert storage.is_muted(-100, 555) is False
    texts = " ".join(n["text"] for n in gw.notices + gw.topic_messages)
    assert "не удалось" in texts.lower()


async def test_mute_action_watch_mode_still_only_reports(storage, chat):
    storage.set_action(-100, "mute")
    storage.set_watch(-100, True)
    gw = FakeGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.muted == [] and gw.banned == [] and gw.deleted == []
    assert len(gw.reports) == 1  # только watch-отчет


async def test_mute_action_counts_in_stats(storage, chat):
    storage.set_action(-100, "mute")
    gw = FakeGateway()
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert storage.stats(-100, now=10_000)["all"]["mutes"] == 1


async def test_double_mute_concurrent_messages_single_report(storage, chat):
    # codex-HIGH: два быстрых спам-сообщения не должны дать два мута/отчета.
    storage.set_action(-100, "mute")
    gw = FakeGateway()
    pipe = make(storage, gw, llm=spam())
    await pipe.handle(msg(message_id=9), is_privileged=False)
    await pipe.handle(msg(message_id=10), is_privileged=False)
    assert gw.muted == [(-100, 555)]  # один мут
    mute_reports = [m for m in gw.topic_messages if "Мут" in m["text"]]
    assert len(mute_reports) == 1


async def test_mute_report_failure_fallback_notice(storage, chat):
    # codex-HIGH: недоставленный отчет не оставляет тихий бессрочный мут -
    # fallback-нотис с подсказкой /unmute.
    storage.set_action(-100, "mute")
    gw = FakeGateway(topic_ok=False)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert storage.is_muted(-100, 555) is True
    assert any("/unmute" in n["text"] for n in gw.notices)


class ApproveDuringMuteGateway(FakeGateway):
    """Админ жмет approve, пока сетевой restrict в полете."""

    def __init__(self, storage):
        super().__init__()
        self._storage = storage

    async def mute_member(self, chat_id, user_id):
        self._storage.approve_user(chat_id, user_id)
        return await super().mute_member(chat_id, user_id)


async def test_mute_compensated_on_concurrent_approve(storage, chat):
    # codex-MEDIUM: approve во время restrict - компенсирующий размут, approved
    # не остается в бессрочном муте.
    storage.set_action(-100, "mute")
    gw = ApproveDuringMuteGateway(storage)
    await make(storage, gw, llm=spam()).handle(msg(), is_privileged=False)
    assert gw.unmuted == [(-100, 555)]
    assert storage.is_muted(-100, 555) is False
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED


async def test_cas_spammer_in_mute_mode_gets_muted(storage, chat):
    # Политика (осознанная): действие чата едино для всех слоев - CAS-спамер в
    # mute-режиме мутится, не банится. Эскалация кнопкой.
    storage.set_action(-100, "mute")
    gw = FakeGateway()
    await make(storage, gw, cas=cas_result(True)).handle(msg(), is_privileged=False)
    assert gw.muted == [(-100, 555)] and gw.banned == []


# --- FR-018: анти-флуд ------------------------------------------------------


class Clock:
    """Управляемое время: флуд-окна проверяются без sleep."""

    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


async def test_flood_of_identical_messages_acts_without_llm(storage, chat):
    # FR-018: burst копий ловится дешевым слоем ДО LLM (инцидент 2026-07-24).
    gw = FakeGateway()
    calls = []

    async def llm(text, signals, system_prompt):
        calls.append(text)
        return LlmVerdict(False, "ham")  # даже "чистый" вердикт не должен спасти

    clock = Clock()
    pipe = make(storage, gw, llm=llm, clock=clock)
    storage.set_action(-100, "mute")
    for i in range(3):
        clock.t = 1000 + i
        await pipe.handle(msg(text="обнал 6000 в день, пиши в личку"), is_privileged=False)
    assert gw.muted == [(-100, 555)]  # действие применено
    assert gw.deleted  # спам-сообщение удалено
    assert storage.stats(-100, now=1000)["all"]["checked"] >= 1
    # LLM звался только на первых двух (третье решил флуд-слой)
    assert len(calls) == 2


async def test_flood_hit_reported_with_layer_flood(storage, chat):
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(3):
        clock.t = 1000 + i
        await pipe.handle(msg(text="одно и то же длинное рекламное сообщение"), is_privileged=False)
    text = (gw.reports + gw.topic_messages)[-1]["text"].lower()
    assert "флуд" in text


async def test_flood_in_watch_mode_only_reports(storage, chat):
    storage.set_watch(-100, True)
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(3):
        clock.t = 1000 + i
        await pipe.handle(msg(text="копия рекламного сообщения про уборку"), is_privileged=False)
    assert gw.banned == [] and gw.muted == [] and gw.deleted == []
    assert len(gw.reports) == 1


async def test_flood_from_privileged_ignored(storage, chat):
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(5):
        clock.t = 1000 + i
        await pipe.handle(msg(text="копия рекламного сообщения про уборку"), is_privileged=True)
    assert gw.banned == [] and gw.muted == []


async def test_approved_flood_alerts_instead_of_action(storage, chat):
    # Флуд от старожила (угнанный аккаунт/рейд) - алерт с кнопками, не авто-бан:
    # та же политика, что у hard-фильтра для approved.
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    storage.get_or_create_user(-100, 555)
    storage.approve_user(-100, 555)
    for i in range(3):
        clock.t = 1000 + i
        await pipe.handle_veteran(msg(text="одно и то же длинное рекламное сообщение"), is_privileged=False)
    assert gw.banned == [] and gw.muted == []
    assert len(gw.topic_messages) == 1
    alert = gw.topic_messages[0]
    assert "флуд" in alert["text"].lower()
    assert [b[0] for b in alert["buttons"]]  # кнопки модерации есть


async def test_slow_messages_are_not_flood(storage, chat):
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(6):
        clock.t = 1000 + i * 300
        await pipe.handle(msg(text=f"сообщение {i}"), is_privileged=False)
    assert gw.banned == [] and gw.muted == []


async def test_edit_does_not_count_toward_flood(storage, chat):
    # Правка - не новое сообщение: три edit'а одного текста не флуд.
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(3):
        clock.t = 1000 + i
        await pipe.handle(msg(text="текст", is_edit=True), is_privileged=False, count_clean=False)
    assert gw.banned == [] and gw.muted == []


async def test_flood_report_links_first_message_not_last(storage):
    # Запрос dwl 2026-08-04: отчет говорит про 3 сообщения - вести должен на
    # первое из них, иначе из топика непонятно, с чего началась серия.
    storage.add_chat(chat_id=-1001451438097, topic_id=7, title="Дом")
    storage.set_watch(-1001451438097, True)
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i, mid in enumerate((90, 95, 99)):
        clock.t = 1000 + i
        await pipe.handle(
            msg(chat_id=-1001451438097, message_id=mid,
                text="одно и то же длинное рекламное сообщение"),
            is_privileged=False,
        )
    text = gw.reports[-1]["text"]
    assert "https://t.me/c/1451438097/90" in text and "/99" not in text


async def test_photo_series_with_same_caption_is_not_flood(storage, chat):
    # Инцидент "Барахолка": три РАЗНЫХ фото с одинаковой подписью - объявления,
    # а не спам-копии. Подпись под правило копий не идет.
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(3):
        clock.t = 1000 + i * 20
        await pipe.handle(
            msg(text="Бесплатно. Только все вместе, что на фото", has_media=True,
                message_id=90 + i),
            is_privileged=False,
        )
    assert gw.banned == [] and gw.muted == [] and gw.reports == []


async def test_textless_messages_do_not_build_trust(storage, chat):
    # Три фото без подписи не должны давать авто-approve: иначе спамер копит
    # доверие картинками, а потом пишет текст уже как approved (его проверяет
    # только узкий hard-фильтр).
    gw = FakeGateway()
    pipe = make(storage, gw, llm=ham())
    for i in range(4):
        await pipe.handle(msg(text="", has_media=True, message_id=10 + i),
                          is_privileged=False)
    user = storage.get_or_create_user(-100, 555)
    assert user.status == UserStatus.NEWCOMER and user.msg_count == 0
    # проверки при этом видимы в статистике - слепой зоны не появилось
    assert storage.stats(-100, now=1000)["all"]["checked"] == 4


async def test_text_messages_still_build_trust(storage, chat):
    gw = FakeGateway()
    pipe = make(storage, gw, llm=ham())
    for i in range(3):
        await pipe.handle(msg(text="привет соседи", message_id=10 + i), is_privileged=False)
    assert storage.get_or_create_user(-100, 555).status == UserStatus.APPROVED


# --- альбомы (media_group) --------------------------------------------------


async def test_album_parts_inherit_caption_and_are_checked(storage, chat):
    # Подпись висит на первом фото; остальные части альбома судим по ней же.
    seen = []

    async def llm(text, signals, system_prompt):
        seen.append(text)
        return LlmVerdict(False, "")

    gw = FakeGateway()
    pipe = make(storage, gw, llm=llm)
    await pipe.handle(msg(text="продам диван 5000", has_media=True, message_id=10,
                          media_group_id="g1"), is_privileged=False)
    await pipe.handle(msg(text="", has_media=True, message_id=11,
                          media_group_id="g1"), is_privileged=False)
    assert seen == ["продам диван 5000", "продам диван 5000"]


async def test_album_gives_one_report_not_per_part(storage, chat):
    # Один вердикт на публикацию: иначе альбом из четырех фото = четыре отчета.
    gw = FakeGateway()
    pipe = make(storage, gw, llm=spam("реклама"))
    storage.set_watch(-100, True)
    for mid in (10, 11, 12):
        await pipe.handle(msg(text="реклама услуг" if mid == 10 else "",
                              has_media=True, message_id=mid, media_group_id="g1"),
                          is_privileged=False)
    assert len(gw.reports) == 1


async def test_album_ban_deletes_all_parts(storage, chat):
    # Спам в альбоме - удаляем публикацию целиком, а не одно фото из четырех.
    gw = FakeGateway()
    pipe = make(storage, gw, llm=spam("реклама"))
    for mid in (10, 11, 12):
        await pipe.handle(msg(text="реклама услуг" if mid == 10 else "",
                              has_media=True, message_id=mid, media_group_id="g1"),
                          is_privileged=False)
    assert sorted(m for _, m in gw.deleted) == [10, 11, 12]


async def test_album_counts_as_one_message_for_flood(storage, chat):
    # Альбом - одна публикация: шесть фото одной пачкой не должны выглядеть
    # как burst из шести сообщений (в "Барахолке" альбомами торгуют штатно).
    gw = FakeGateway()
    clock = Clock()
    pipe = make(storage, gw, llm=ham(), clock=clock)
    for i in range(6):
        clock.t = 1000 + i
        await pipe.handle(msg(text="продам вещи" if i == 0 else "", has_media=True,
                              message_id=10 + i, media_group_id="g1"),
                          is_privileged=False)
    assert gw.banned == [] and gw.muted == []


async def test_auto_ban_mutes_user_in_other_chats(storage, chat):
    # FR-022: спамер, пойманный автоматикой, в остальных чатах получает мут.
    storage.add_chat(chat_id=-200, topic_id=8, title="Соседний")
    gw = FakeGateway()
    pipe = make(storage, gw, llm=spam("реклама"))
    await pipe.handle(msg(text="реклама услуг"), is_privileged=False)
    assert (-100, 555) in gw.banned          # в своем чате бан
    assert (-200, 555) in gw.muted           # в соседнем - мут, не бан
    assert (-200, 555) not in gw.banned


async def test_quarantine_mode_appeals_instead_of_banning(storage, chat):
    # FR-024: в режиме quarantine спам получает кнопку, а не мгновенный бан.
    storage.set_action(-100, "quarantine")
    gw = FakeGateway()
    pipe = make(storage, gw, llm=spam("реклама"))
    await pipe.handle(msg(text="реклама услуг", message_id=42), is_privileged=False)
    assert gw.banned == [] and gw.deleted == []
    assert gw.chat_messages and [b[0] for b in gw.chat_messages[-1]["buttons"]] == ["Это не спам"]
    assert storage.has_pending_quarantine(-100, 42) is True


async def test_quarantine_mode_in_watch_only_reports(storage, chat):
    storage.set_action(-100, "quarantine")
    storage.set_watch(-100, True)
    gw = FakeGateway()
    pipe = make(storage, gw, llm=spam("реклама"))
    await pipe.handle(msg(text="реклама услуг", message_id=42), is_privileged=False)
    assert gw.chat_messages == [] and len(gw.reports) == 1


# --- US-004, US-006: per-chat промпт доезжает до LLM -------------------------


async def test_chat_prompt_from_db_reaches_llm(storage, chat):
    seen = {}

    async def llm(text, signals, system_prompt):
        seen["prompt"] = system_prompt
        from spamogon.detection.llm import LlmVerdict
        return LlmVerdict(False, "")

    storage.set_prompt(-100, "тематика: барахолка, продажи железа - норма")
    await make(storage, FakeGateway(), llm=llm).handle(msg(), is_privileged=False)

    assert seen["prompt"] == "тематика: барахолка, продажи железа - норма"


async def test_prompt_change_applies_to_next_message_without_restart(storage, chat):
    seen = []

    async def llm(text, signals, system_prompt):
        seen.append(system_prompt)
        from spamogon.detection.llm import LlmVerdict
        return LlmVerdict(False, "")

    pipe = make(storage, FakeGateway(), llm=llm)
    storage.set_prompt(-100, "промпт А")
    await pipe.handle(msg(message_id=1), is_privileged=False)
    storage.set_prompt(-100, "промпт Б")
    await pipe.handle(msg(message_id=2), is_privileged=False)

    assert seen == ["промпт А", "промпт Б"]  # тот же процесс, без рестарта

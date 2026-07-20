import pytest

from spamogon.models import IncomingMessage
from spamogon.participant import ReportHandler
from tests.fakes import FakeGateway


def reported(**kw):
    base = dict(chat_id=-100, user_id=555, message_id=9, text="спам-текст", author_name="Спамер")
    base.update(kw)
    return IncomingMessage(**base)


def priv(value):
    """Ленивый резолвер привилегий цели (заменяет прежний target_is_privileged)."""

    async def resolve():
        return value

    return resolve


@pytest.fixture
def gw():
    return FakeGateway()


def make(storage, gw, clock=None):
    return ReportHandler(storage=storage, gateway=gw, clock=clock or (lambda: 1000.0))


@pytest.fixture
def chat(storage):
    storage.add_chat(-100, topic_id=7, title="Чат")


async def test_report_forwards_to_topic_with_buttons_and_deletes_command(storage, gw, chat):
    h = make(storage, gw)
    await h.report(
        reported(),
        reporter_id=1,
        reporter_name="Аноним",
        report_message_id=99,
        resolve_target_privileged=priv(False),
    )
    assert gw.deleted == [(-100, 99)]  # вызов /report удален из чата
    msg = gw.topic_messages[-1]
    assert msg["topic_id"] == 7
    labels = [b[0] for b in msg["buttons"]]
    assert labels == ["Забанить", "Игнор"]
    assert "спам-текст" in msg["text"]


async def test_report_on_approved_routed_to_admin_topic_without_ban(storage, gw, chat):
    # PROD1: жалоба на approved НЕ теряется молча - уходит в админ-топик с
    # пометкой, но без авто-бана (approved мог стать спамером после одобрения).
    storage.approve_user(-100, 555)
    h = make(storage, gw)
    await h.report(
        reported(),
        reporter_id=1,
        reporter_name="Аноним",
        report_message_id=99,
        resolve_target_privileged=priv(False),
    )
    assert gw.deleted == [(-100, 99)]
    assert gw.banned == []  # без авто-бана
    msg = gw.topic_messages[-1]
    assert msg["topic_id"] == 7
    assert "approved" in msg["text"].lower()
    assert "555" in msg["text"]


async def test_report_on_privileged_is_silent(storage, gw, chat):
    h = make(storage, gw)
    await h.report(
        reported(),
        reporter_id=1,
        reporter_name="Аноним",
        report_message_id=99,
        resolve_target_privileged=priv(True),
    )
    assert gw.topic_messages == []


async def test_report_rate_limited_per_user(storage, gw, chat):
    now = {"t": 1000.0}
    h = make(storage, gw, clock=lambda: now["t"])
    kw = dict(reporter_id=1, reporter_name="A", resolve_target_privileged=priv(False))
    await h.report(reported(user_id=555), report_message_id=1, **kw)
    await h.report(reported(user_id=556), report_message_id=2, **kw)  # в пределах минуты
    assert len(gw.topic_messages) == 1
    now["t"] += 120
    await h.report(reported(user_id=557), report_message_id=3, **kw)
    assert len(gw.topic_messages) == 2


async def test_report_rate_limited_does_not_spend_network(storage, gw, chat):
    # C2: повторная жалоба в окне не должна тратить delete_message.
    now = {"t": 1000.0}
    h = make(storage, gw, clock=lambda: now["t"])
    kw = dict(reporter_name="A", resolve_target_privileged=priv(False))
    await h.report(reported(), reporter_id=1, report_message_id=1, **kw)
    await h.report(reported(), reporter_id=1, report_message_id=2, **kw)  # в окне
    assert gw.deleted == [(-100, 1)]


async def test_report_on_approved_consumes_rate_limit(storage, gw, chat):
    # C2: жалоба на approved всё равно списывает лимит жалобщика - вторая жалоба
    # в окне подавляется (approved теперь роутится, но лимит общий, PROD1+C2).
    storage.approve_user(-100, 555)
    now = {"t": 1000.0}
    h = make(storage, gw, clock=lambda: now["t"])
    await h.report(
        reported(user_id=555), reporter_id=1, reporter_name="A",
        report_message_id=1, resolve_target_privileged=priv(False),
    )
    await h.report(
        reported(user_id=999), reporter_id=1, reporter_name="A",
        report_message_id=2, resolve_target_privileged=priv(False),
    )
    assert len(gw.topic_messages) == 1  # первая (approved) прошла, вторая подавлена
    assert "approved" in gw.topic_messages[0]["text"].lower()


async def test_report_media_forward_failure_flags_missing_proof(storage, gw, chat):
    # C7: если форвард исходного медиа-сообщения не прошёл, жалоба не должна
    # уйти без пометки - в тексте появляется предупреждение о недостающем медиа.
    gw = FakeGateway(forward_ok=False)
    h = make(storage, gw)
    await h.report(
        reported(user_id=555, message_id=77, text="", has_media=True),
        reporter_id=1,
        reporter_name="Аноним",
        report_message_id=99,
        resolve_target_privileged=priv(False),
    )
    assert gw.forwards  # попытка форварда была
    assert "медиа" in gw.topic_messages[-1]["text"].lower()


async def test_report_media_suffix_kept_within_telegram_limit(storage, gw, chat):
    # C3×C7: длинное многострочное media-сообщение + суффикс «медиа не удалось
    # приложить» должны уложиться в 4096 (суффикс учитывается ПРИ обрезке, а не
    # дописывается после clamp) - иначе Telegram отвергнет sendMessage и жалоба
    # с кнопками потеряется. Суффикс при этом не срезается.
    gw = FakeGateway(forward_ok=False)
    h = make(storage, gw)
    await h.report(
        reported(user_id=555, message_id=77, text="a\n" * 5000, has_media=True),
        reporter_id=1,
        reporter_name="Аноним",
        report_message_id=99,
        resolve_target_privileged=priv(False),
    )
    text = gw.topic_messages[-1]["text"]
    assert len(text) <= 4096
    assert "медиа" in text.lower()  # предупреждение о недостающем доказательстве не срезано


async def test_report_forwards_original_message_for_media_proof(storage, gw, chat):
    # C7: медиа-жалоба форвардит исходное сообщение (доказательство), а не
    # только текстовую копию.
    h = make(storage, gw)
    await h.report(
        reported(user_id=555, message_id=77, text="", has_media=True),
        reporter_id=1,
        reporter_name="Аноним",
        report_message_id=99,
        resolve_target_privileged=priv(False),
    )
    assert gw.forwards == [{"topic_id": 7, "from_chat_id": -100, "message_id": 77}]
    # кнопки модерации по-прежнему приходят отдельным сообщением
    assert [b[0] for b in gw.topic_messages[-1]["buttons"]] == ["Забанить", "Игнор"]


async def test_bare_report_is_rate_limited(storage, gw, chat):
    # C2: bare /report (без reply) тоже под rate-limit - поток bare-жалоб не
    # должен жечь delete в обход лимита. Первая удаляет команду, вторая в окне - нет.
    now = {"t": 1000.0}
    h = make(storage, gw, clock=lambda: now["t"])
    await h.report_no_target(chat_id=-100, reporter_id=1, report_message_id=1)
    await h.report_no_target(chat_id=-100, reporter_id=1, report_message_id=2)  # в окне
    assert gw.deleted == [(-100, 1)]
    now["t"] += 120
    await h.report_no_target(chat_id=-100, reporter_id=1, report_message_id=3)  # окно прошло
    assert gw.deleted == [(-100, 1), (-100, 3)]


async def test_bare_report_shares_limit_with_targeted_report(storage, gw, chat):
    # C2: лимит общий - targeted /report расходует тот же счётчик, что и bare.
    now = {"t": 1000.0}
    h = make(storage, gw, clock=lambda: now["t"])
    await h.report(
        reported(), reporter_id=1, reporter_name="A", report_message_id=1,
        resolve_target_privileged=priv(False),
    )
    await h.report_no_target(chat_id=-100, reporter_id=1, report_message_id=2)  # в окне
    assert gw.deleted == [(-100, 1)]  # bare-жалоба подавлена общим лимитом


async def test_bare_report_in_unknown_chat_ignored(storage, gw):
    h = make(storage, gw)
    await h.report_no_target(chat_id=-999, reporter_id=1, report_message_id=1)
    assert gw.deleted == []


async def test_report_in_unknown_chat_ignored(storage, gw):
    h = make(storage, gw)
    await h.report(
        reported(chat_id=-999),
        reporter_id=1,
        reporter_name="A",
        report_message_id=1,
        resolve_target_privileged=priv(False),
    )
    assert gw.topic_messages == [] and gw.deleted == []


class FlakySendGateway(FakeGateway):
    """Первый send_topic_message падает (False), второй проходит - R5."""

    def __init__(self):
        super().__init__()
        self.fail_first = True

    async def send_topic_message(self, topic_id, text, buttons=None):
        await super().send_topic_message(topic_id, text, buttons)
        if self.fail_first:
            self.fail_first = False
            return False
        return True


async def test_report_retries_failed_send_once(storage):
    # R5 (C3×C7): gateway гасит ошибку в False - жалоба не должна тонуть молча.
    storage.add_chat(-100, topic_id=7, title="Чат")
    gw = FlakySendGateway()
    handler = ReportHandler(storage=storage, gateway=gw, clock=lambda: 1000.0)

    async def not_priv():
        return False

    await handler.report(
        IncomingMessage(chat_id=-100, user_id=9, message_id=5, text="спам"),
        reporter_id=1, reporter_name="Вася", report_message_id=6,
        resolve_target_privileged=not_priv,
    )
    # две попытки send (ретрай), жалоба в итоге доставлена
    assert len(gw.topic_messages) == 2

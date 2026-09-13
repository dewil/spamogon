"""Границы бана на входе: решения админа, watch и восстановление (FR-028)."""

import asyncio
import sqlite3

import pytest

from spamogon.admin import Admin
from spamogon.detection.ladder import BanlistHit
from spamogon.gateway import BanOutcome
from spamogon.models import UserStatus
from spamogon.pipeline import Pipeline
from spamogon.storage import Storage
from tests.fakes import FakeGateway, ham
from tests.test_handlers_protected import CFG


async def hit(uid):
    return BanlistHit("lols")


def pipeline(storage, gw, check=hit):
    return Pipeline(storage=storage, gateway=gw, config=CFG,
                    banlist_check=check, llm_classify=ham())


@pytest.mark.parametrize("exemption", ["approved", "owner", "unknown_chat"])
async def test_join_preserves_exemptions(storage, exemption):
    if exemption != "unknown_chat":
        storage.add_chat(-100, 7, "Чат")
    uid = CFG.owner_id if exemption == "owner" else 42
    if exemption == "approved":
        storage.approve_user(-100, uid)

    async def forbidden(uid):
        pytest.fail("Не должно быть даже запроса к спискам")

    gw = FakeGateway()
    assert await pipeline(storage, gw, forbidden).check_join(-100, uid) is False
    assert gw.banned == [] and gw.reports == []


@pytest.mark.parametrize("change", ["approve", "watch", "delete_chat"])
async def test_join_rechecks_admin_changes_after_lookup(storage, change):
    storage.add_chat(-100, 7, "Чат")

    async def check(uid):
        if change == "approve":
            storage.approve_user(-100, uid)
        elif change == "watch":
            storage.set_watch(-100, True)
        else:
            storage.delete_chat(-100)
        return BanlistHit("lols")

    gw = FakeGateway()
    result = await pipeline(storage, gw, check).check_join(-100, 42)
    assert result is (change == "watch")
    assert gw.banned == [] and gw.deleted == []
    assert bool(gw.reports) == (change == "watch")


async def test_join_reputation_does_not_ban_or_count_clean(storage):
    storage.add_chat(-100, 7, "Чат")

    async def check(uid):
        return BanlistHit("lols", 8, 44.44, banned=False)

    gw = FakeGateway()
    assert await pipeline(storage, gw, check).check_join(-100, 42) is False
    assert gw.banned == [] and gw.reports == []
    assert storage.get_or_create_user(-100, 42).msg_count == 0


@pytest.mark.parametrize("action", ["ban", "mute", "quarantine"])
async def test_join_ban_uses_durable_enforcement_without_message(storage, action):
    storage.add_chat(-100, 7, "Чат")
    storage.set_action(-100, action)
    gw = FakeGateway(ban_outcome=BanOutcome.FLOOD)
    pipe = pipeline(storage, gw)
    assert await pipe.check_join(-100, 42) is True
    assert storage.list_ban_intents()
    assert gw.deleted == [] and gw.muted == []
    gw.ban_outcome = BanOutcome.OK
    await pipe.reconcile_pending_bans()
    assert storage.get_or_create_user(-100, 42).status == UserStatus.BANNED
    assert storage.list_ban_intents() == []
    assert gw.reports[-1]["unban_target"] == (-100, 42)
    assert "lols" in gw.reports[-1]["text"]
    assert "при входе" in gw.reports[-1]["text"]


async def test_concurrent_join_does_not_double_ban(storage):
    storage.add_chat(-100, 7, "Чат")
    both_started = asyncio.Event()
    count = 0

    async def check(uid):
        nonlocal count
        count += 1
        if count == 2:
            both_started.set()
        await both_started.wait()
        return BanlistHit("lols")

    gw = FakeGateway()
    pipe = pipeline(storage, gw, check)
    await asyncio.wait_for(asyncio.gather(pipe.check_join(-100, 42), pipe.check_join(-100, 42)), 1)
    assert gw.banned == [(-100, 42)] and len(gw.reports) == 1


def test_cleanup_migrates_old_database_and_survives_reregistration(storage_path):
    with sqlite3.connect(storage_path) as conn:
        conn.execute("CREATE TABLE chats (chat_id INTEGER PRIMARY KEY, topic_id INTEGER UNIQUE NOT NULL, "
                     "title TEXT NOT NULL, watch INTEGER NOT NULL DEFAULT 0, llm_prompt TEXT)")
        conn.execute("INSERT INTO chats (chat_id, topic_id, title) VALUES (-100, 7, 'Чат')")
    st = Storage.connect(storage_path)
    try:
        assert st.get_chat(-100).cleanup is False
        st.set_cleanup(-100, True)
        st.add_chat(-100, 8, "Новое имя")
        assert st.get_chat(-100).cleanup is True
    finally:
        st.close()


async def test_cleanup_invalid_mode_preserves_setting(storage):
    storage.add_chat(-100, 7, "Чат")
    storage.set_cleanup(-100, True)
    gw = FakeGateway()
    await Admin(storage, gw, CFG).cleanup(-100, 7, "maybe")
    assert storage.get_chat(-100).cleanup is True
    assert "Использование" in gw.topic_messages[-1]["text"]


@pytest.mark.parametrize("raises", [False, True])
async def test_cleanup_failure_is_logged_and_not_raised(storage, caplog, raises):
    storage.add_chat(-100, 7, "Чат")
    storage.set_cleanup(-100, True)

    class Gateway(FakeGateway):
        async def delete_message(self, chat_id, message_id):
            if raises:
                raise RuntimeError("Telegram offline")
            return False

    await pipeline(storage, Gateway()).cleanup_service_message(-100, 9)
    assert "уборка" in caplog.text


async def test_lols_join_ban_is_named_in_stats(storage):
    storage.add_chat(-100, 7, "Чат")
    gw = FakeGateway()
    await pipeline(storage, gw).check_join(-100, 42)
    stats = storage.stats(-100)["all"]
    assert stats["bans_lols"] == 1 and stats["bans_cas"] == 0
    await Admin(storage, gw, CFG).stats(-100)
    assert "lols 1" in gw.topic_messages[-1]["text"]

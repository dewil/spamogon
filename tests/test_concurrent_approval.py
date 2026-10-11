"""Blind FR-032 / US-029 pending-check outcome tests, no live APIs."""
import asyncio

import pytest

from spamogon.config import Config
from spamogon.detection.ladder import BanlistHit
from spamogon.detection.llm import LlmVerdict
from spamogon.models import IncomingMessage, UserStatus
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway


def seed(storage, chat=-100, user=555):
    storage.add_chat(chat, 7, "Synthetic")
    storage.get_or_create_user(chat, user)
    for _ in range(2):
        storage.count_clean_message(chat, user, 3)


async def no_banlist(user_id):
    return None


async def ham(*args):
    return LlmVerdict(False, "synthetic ordinary message")


def make(storage, llm=ham, banlist=no_banlist, gateway=None):
    return Pipeline(storage=storage, gateway=gateway or FakeGateway(),
                    config=Config(bot_token="test-placeholder", admin_chat_id=-500, owner_id=1,
                                  llm_base_url="http://llm.invalid", llm_model="mock",
                                  llm_token="test-placeholder", newcomer_threshold=3),
                    banlist_check=banlist, llm_classify=llm, clock=lambda: 1000.0)


def msg(mid=10, **over):
    return IncomingMessage(**(dict(chat_id=-100, user_id=555, message_id=mid, text="pending") | over))


def state(storage, chat=-100, user=555):
    return storage.get_or_create_user(chat, user)


async def cleanup(task, release):
    release.set()
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("mode", ["ban", "mute", "watch", "quarantine"])
@pytest.mark.parametrize("manual", [False, True])
async def test_pending_spam_survives_threshold_ham_but_manual_approve_wins(storage, mode, manual):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    async def llm(text, signals, prompt):
        if text == "pending":
            entered.set()
            await release.wait()
            return LlmVerdict(True, "synthetic explicit spam")
        return await ham()
    gateway = FakeGateway()
    pipe = make(storage, llm, gateway=gateway)
    if mode == "watch":
        storage.set_watch(-100, True)
    else:
        storage.set_action(-100, mode)
    pending = asyncio.create_task(pipe.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await pipe.handle(msg(11, text="synthetic ham"), is_privileged=False)
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        if manual:
            storage.approve_user(-100, 555)
        release.set()
        await asyncio.wait_for(pending, 2)
        if manual:
            assert gateway.banned == [] and gateway.muted == [] and gateway.deleted == []
            assert state(storage).status == UserStatus.APPROVED
        elif mode == "ban":
            assert gateway.banned == [(-100, 555)] and gateway.deleted == [(-100, 10)]
            assert state(storage).status == UserStatus.BANNED
        elif mode == "mute":
            assert gateway.muted == [(-100, 555)] and storage.is_muted(-100, 555)
            assert state(storage).status == UserStatus.NEWCOMER
        elif mode == "watch":
            assert gateway.banned == [] and gateway.deleted == [] and len(gateway.reports) == 1
            assert state(storage).status == UserStatus.NEWCOMER
        else:
            assert storage.has_pending_quarantine(-100, 10)
            assert gateway.banned == [] and gateway.deleted == []
            assert state(storage).status == UserStatus.NEWCOMER
    finally:
        await cleanup(pending, release)


async def test_all_clean_promotes_only_after_last_pending_check_finishes(storage):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    async def llm(text, signals, prompt):
        if text == "pending":
            entered.set()
            await release.wait()
        return await ham()
    pipe = make(storage, llm)
    pending = asyncio.create_task(pipe.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await pipe.handle(msg(11, text="other ham"), is_privileged=False)
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        release.set()
        await asyncio.wait_for(pending, 2)
        assert state(storage).msg_count == 4 and state(storage).status == UserStatus.APPROVED
    finally:
        await cleanup(pending, release)


async def test_external_count_clean_vouch_path_obeys_active_pipeline_guard(storage):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    async def llm(*args):
        entered.set()
        await release.wait()
        return LlmVerdict(True, "synthetic explicit spam")
    gateway = FakeGateway()
    pending = asyncio.create_task(make(storage, llm, gateway=gateway).handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert storage.count_clean_message(-100, 555, 3) == (3, False)
        release.set()
        await asyncio.wait_for(pending, 2)
        assert gateway.banned == [(-100, 555)]
    finally:
        await cleanup(pending, release)


@pytest.mark.parametrize("failure", ["unavailable", "exception", "cancel"])
async def test_failed_check_blocks_group_keeps_counts_and_next_new_ham_can_promote(storage, failure):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    async def llm(text, signals, prompt):
        if text == "pending":
            entered.set()
            await release.wait()
            if failure == "exception":
                raise RuntimeError("synthetic error")
            return None
        return await ham()
    pipe = make(storage, llm)
    pending = asyncio.create_task(pipe.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await pipe.handle(msg(11, text="other ham"), is_privileged=False)
        if failure == "cancel":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            release.set()
            if failure == "exception":
                with pytest.raises(RuntimeError):
                    await pending
            else:
                await pending
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        await pipe.handle(msg(12, text="", has_media=True), is_privileged=False)
        assert state(storage).status == UserStatus.NEWCOMER
        await pipe.handle(msg(13, text="new ham"), is_privileged=False)
        assert state(storage).msg_count == 4 and state(storage).status == UserStatus.APPROVED
    finally:
        await cleanup(pending, release)


@pytest.mark.parametrize("outcome", ["spam", "error", "clean", "bot"])
async def test_join_pending_group_survives_third_ham_and_releases_conservatively(storage, outcome):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0
    async def banlist(user_id):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
            if outcome == "error":
                raise RuntimeError("synthetic join error")
            return BanlistHit(source="cas") if outcome == "spam" else None
        return None
    gateway = FakeGateway()
    pipe = make(storage, banlist=banlist, gateway=gateway)
    pending = asyncio.create_task(pipe.check_join(-100, 555, is_bot=outcome == "bot"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await pipe.handle(msg(11, text="third ham"), is_privileged=False)
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        release.set()
        if outcome == "error":
            assert await pending is False  # preserve check_join ban-list fail-open
        else:
            await pending
        if outcome == "spam":
            assert gateway.banned == [(-100, 555)]
        elif outcome == "clean":
            assert state(storage).status == UserStatus.APPROVED
        else:
            assert state(storage).status == UserStatus.NEWCOMER
            await pipe.handle(msg(12, text="new ham"), is_privileged=False)
            assert state(storage).status == UserStatus.APPROVED
    finally:
        await cleanup(pending, release)


async def test_two_pipelines_share_guard_but_other_chat_and_user_promote_independently(storage):
    seed(storage)
    seed(storage, chat=-200)
    seed(storage, user=556)
    entered, release = asyncio.Event(), asyncio.Event()
    async def pending_llm(*args):
        entered.set()
        await release.wait()
        return LlmVerdict(True, "synthetic explicit spam")
    gateway = FakeGateway()
    first = make(storage, pending_llm, gateway=gateway)
    second = make(storage)
    pending = asyncio.create_task(first.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await second.handle(msg(11, text="ham"), is_privileged=False)
        assert state(storage).status == UserStatus.NEWCOMER
        for chat, user in ((-200, 555), (-100, 556)):
            await second.handle(msg(12, text="ham", chat_id=chat, user_id=user), is_privileged=False)
            assert state(storage, chat, user).status == UserStatus.APPROVED
        release.set()
        await pending
        assert gateway.banned == [(-100, 555)]
    finally:
        await cleanup(pending, release)


@pytest.mark.parametrize("case", ["textless", "edit", "service", "privileged", "approved"])
async def test_no_credit_and_early_gates_do_not_leave_residual_tickets(storage, case):
    seed(storage)
    storage.count_clean_message(-100, 555, 100)  # accumulated count above production threshold
    gateway = FakeGateway()
    pipe = make(storage, gateway=gateway)
    if case == "approved":
        storage.approve_user(-100, 555)
    over = {"textless": {"text": "", "has_media": True}, "edit": {"is_edit": True},
            "service": {"is_service": True}}.get(case, {})
    await pipe.handle(msg(**over), is_privileged=case == "privileged", count_clean=case != "edit")
    assert state(storage).msg_count == 3
    assert state(storage).status == (UserStatus.APPROVED if case == "approved" else UserStatus.NEWCOMER)
    assert gateway.banned == [] and gateway.muted == []
    if case != "approved":
        await pipe.handle(msg(11, text="new ham"), is_privileged=False)
        assert state(storage).status == UserStatus.APPROVED


async def test_album_still_counts_one_credit_across_pending_group(storage):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    async def llm(text, signals, prompt):
        if text == "pending":
            entered.set()
            await release.wait()
        return await ham()
    pipe = make(storage, llm)
    pending = asyncio.create_task(pipe.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        for mid in (11, 12, 13):
            await pipe.handle(msg(mid, text="Synthetic item" if mid == 11 else "", has_media=True,
                                  media_group_id="synthetic-album"), is_privileged=False)
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        release.set()
        await pending
        assert state(storage).msg_count == 4 and state(storage).status == UserStatus.APPROVED
    finally:
        await cleanup(pending, release)


async def test_genuine_quarantine_vouch_cannot_promote_past_pending_spam(storage):
    from spamogon.quarantine import start_quarantine, vouch
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    async def llm(*args):
        entered.set()
        await release.wait()
        return LlmVerdict(True, "synthetic explicit spam")
    gateway = FakeGateway()
    # A different appeal exists already; vouch uses the shared Storage counter.
    assert await start_quarantine(storage, gateway, -100, 555, 42, "synthetic appeal",
                                  clock=lambda: 1000.0)
    pipe = make(storage, llm, gateway=gateway)
    pending = asyncio.create_task(pipe.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert await vouch(storage, gateway, -100, 42, voucher_id=777)
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        release.set()
        await pending
        assert gateway.banned == [(-100, 555)]
    finally:
        await cleanup(pending, release)


async def test_manual_approval_during_network_effect_retains_existing_compensation(storage):
    seed(storage)
    entered, release = asyncio.Event(), asyncio.Event()
    class PendingGateway(FakeGateway):
        async def ban_member(self, chat_id, user_id):
            entered.set()
            await release.wait()
            return await super().ban_member(chat_id, user_id)
    async def llm(text, signals, prompt):
        return LlmVerdict(text == "pending", "synthetic verdict")
    gateway = PendingGateway()
    pipe = make(storage, llm, gateway=gateway)
    pending = asyncio.create_task(pipe.handle(msg(), is_privileged=False))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await pipe.handle(msg(11, text="ham"), is_privileged=False)
        assert state(storage).msg_count == 3 and state(storage).status == UserStatus.NEWCOMER
        storage.approve_user(-100, 555)
        release.set()
        await pending
        assert state(storage).status == UserStatus.APPROVED
        assert gateway.banned == [(-100, 555)] and gateway.unbanned == [(-100, 555)]
        assert storage.list_ban_intents() == []
    finally:
        await cleanup(pending, release)

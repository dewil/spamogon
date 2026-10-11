"""Blind regression: recorded album spam cannot later receive clean trust."""
import asyncio

from spamogon.config import Config
from spamogon.detection.albums import AlbumTracker
from spamogon.detection.llm import LlmVerdict
from spamogon.models import IncomingMessage, UserStatus
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway


def test_recorded_spam_album_cannot_claim_clean_credit():
    albums = AlbumTracker()
    albums.remember(-100, "synthetic-album", 10, "подпись", now=1000.0)
    albums.mark_spam(-100, "synthetic-album")
    assert albums.claim_clean(-100, "synthetic-album") is False


async def test_pending_ham_after_completed_spam_does_not_increase_album_trust(storage):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def no_banlist(user_id):
        return None

    async def llm(text, signals, prompt):
        calls.append(text)
        if len(calls) == 1:
            started.set()
            await release.wait()
            return LlmVerdict(False, "обычная подпись")
        return LlmVerdict(True, "запрещенная реклама")

    storage.add_chat(chat_id=-100, topic_id=7, title="Синтетический чат")
    storage.set_watch(-100, False)
    gateway = FakeGateway()
    pipe = Pipeline(storage=storage, gateway=gateway,
                    config=Config(bot_token="test-placeholder", admin_chat_id=-500, owner_id=1,
                                  llm_base_url="http://llm.invalid", llm_model="mock",
                                  llm_token="test-placeholder", newcomer_threshold=3),
                    banlist_check=no_banlist, llm_classify=llm, clock=lambda: 1000.0)

    def part(mid):
        return IncomingMessage(chat_id=-100, user_id=555, message_id=mid,
                               text="Синтетическая подпись", has_media=True,
                               media_group_id="synthetic-album")

    pending_ham = asyncio.create_task(pipe.handle(part(10), is_privileged=False))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        await pipe.handle(part(11), is_privileged=False)
        assert len(calls) == 2
        assert gateway.banned == [(-100, 555)]
        assert storage.get_or_create_user(-100, 555).msg_count == 0
        release.set()
        await asyncio.wait_for(pending_ham, timeout=2)
        user = storage.get_or_create_user(-100, 555)
        assert user.msg_count == 0
        assert user.status != UserStatus.APPROVED
    finally:
        release.set()
        if not pending_ham.done():
            pending_ham.cancel()
        await asyncio.gather(pending_ham, return_exceptions=True)

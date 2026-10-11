"""SDD-01: clean publication accounting within one AlbumTracker lifetime.

Independent public Pipeline.handle tests; no API requests or implementation reads.
"""
from spamogon.config import Config
from spamogon.detection.llm import LlmVerdict
from spamogon.models import IncomingMessage, UserStatus
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway


async def no_banlist(user_id):
    return None


async def ham(text, signals, prompt):
    return LlmVerdict(False, "обычная подпись")


def make(storage, llm=ham):
    for chat_id in (-100, -200):
        storage.add_chat(chat_id=chat_id, topic_id=7, title="Синтетический чат")
    return Pipeline(storage=storage, gateway=FakeGateway(),
                    config=Config(bot_token="test-placeholder", admin_chat_id=-500, owner_id=1,
                                  llm_base_url="http://llm.invalid", llm_model="mock",
                                  llm_token="test-placeholder", newcomer_threshold=3),
                    banlist_check=no_banlist, llm_classify=llm, clock=lambda: 1000.0)


def part(mid, text="", group="synthetic-album", chat=-100, edit=False):
    return IncomingMessage(chat_id=chat, user_id=555, message_id=mid,
                           text=text, has_media=True, media_group_id=group, is_edit=edit)


def count(storage, chat=-100):
    return storage.get_or_create_user(chat, 555).msg_count


async def test_captionless_first_does_not_consume_clean_album_credit(storage):
    seen = []

    async def llm(text, signals, prompt):
        seen.append(text)
        return await ham(text, signals, prompt)

    pipe = make(storage, llm)
    await pipe.handle(part(10), is_privileged=False)
    assert count(storage) == 0 and seen == []
    await pipe.handle(part(11, "Продам стул"), is_privileged=False)
    assert count(storage) == 1 and seen == ["Продам стул"]
    for mid in (12, 13, 14):
        await pipe.handle(part(mid), is_privileged=False)
        assert count(storage) == 1
    assert storage.get_or_create_user(-100, 555).status == UserStatus.NEWCOMER
    assert seen == ["Продам стул"] * 4


async def test_edit_does_not_consume_clean_album_credit(storage):
    pipe = make(storage)
    await pipe.handle(part(10, "Продам стул", edit=True), is_privileged=False, count_clean=False)
    assert count(storage) == 0
    await pipe.handle(part(11, "Продам стул"), is_privileged=False)
    assert count(storage) == 1
    await pipe.handle(part(12), is_privileged=False)
    assert count(storage) == 1


async def test_unavailable_llm_does_not_consume_clean_album_credit(storage):
    seen = []

    async def llm(text, signals, prompt):
        seen.append(text)
        return None if len(seen) == 1 else LlmVerdict(False, "обычная подпись")

    pipe = make(storage, llm)
    await pipe.handle(part(10, "Продам стул"), is_privileged=False)
    assert count(storage) == 0
    await pipe.handle(part(11), is_privileged=False)
    assert count(storage) == 1
    await pipe.handle(part(12), is_privileged=False)
    assert count(storage) == 1
    assert seen == ["Продам стул"] * 3


async def test_separate_album_ids_each_receive_one_clean_credit(storage):
    pipe = make(storage)
    for group, mid in (("album-a", 10), ("album-b", 20)):
        await pipe.handle(part(mid, "Продам стул", group=group), is_privileged=False)
        await pipe.handle(part(mid + 1, group=group), is_privileged=False)
    assert count(storage) == 2
    assert storage.get_or_create_user(-100, 555).status == UserStatus.NEWCOMER


async def test_same_album_id_in_different_chats_receives_separate_credit(storage):
    pipe = make(storage)
    for chat in (-100, -200):
        await pipe.handle(part(10, "Продам стул", chat=chat), is_privileged=False)
        await pipe.handle(part(11, chat=chat), is_privileged=False)
    assert count(storage, -100) == 1
    assert count(storage, -200) == 1

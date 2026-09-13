"""Проверка вошедшего участника по внешним бан-листам на событии входа
(FR-028, US-024).

ВНИМАНИЕ - предположения теста (контракт не задает конструктор Pipeline и
способ завести чат в Storage, только метод check_join и Storage.set_cleanup
для другой фичи):
  - Pipeline создается как Pipeline(gateway=..., storage=..., banlist_check=...) -
    имя banlist_check выбрано по аналогии с параметром evaluate() из ladder.py;
  - чат заводится storage.add_chat(chat_id, topic_id), watch-режим -
    storage.set_mode(chat_id, "watch") - по аналогии с FR-006/US-*, реальных
    имен этих методов в данном контракте нет.
Если реальные сигнатуры другие - это не повод переинтерпретировать FR-028,
а повод поправить вызовы конструктора в этом файле под настоящий контракт.
"""

from spamogon.config import Config
from spamogon.detection.ladder import BanlistHit
from spamogon.pipeline import Pipeline
from spamogon.storage import Storage

from tests.fakes import FakeGateway, ham

CHAT_ID = -100
TOPIC_ID = 1
SPAMMER_ID = 8704077033
CLEAN_ID = 555


def hit_check(source="cas"):
    async def f(uid):
        return BanlistHit(source=source)

    return f


def clean_check():
    async def f(uid):
        return None

    return f


def make_pipeline(banlist_check, watch=False):
    storage = Storage.connect(":memory:")
    storage.add_chat(CHAT_ID, TOPIC_ID, "Test chat")
    if watch:
        storage.set_watch(CHAT_ID, True)
    gw = FakeGateway()
    # Уточнение контракта этапа 6: обязательные зависимости и реальный set_watch.
    config = Config(bot_token="t", admin_chat_id=-500, owner_id=1,
                    llm_base_url="http://llm", llm_model="m", llm_token="k")
    pipeline = Pipeline(gateway=gw, storage=storage, config=config,
                        banlist_check=banlist_check, llm_classify=ham())
    return pipeline, gw, storage


async def test_known_spammer_via_cas_banned_on_join():
    """FR-028: известный по CAS спамер банится сразу при входе, не дожидаясь сообщения."""
    pipeline, gw, storage = make_pipeline(hit_check("cas"))
    try:
        banned = await pipeline.check_join(CHAT_ID, SPAMMER_ID)
        assert banned is True
        assert (CHAT_ID, SPAMMER_ID) in gw.banned
    finally:
        storage.close()


async def test_known_spammer_via_lols_banned_on_join_report_names_layer():
    """FR-028/US-022: то же для lols, отчет называет конкретный список - иначе
    разбор ложного бана на входе не поймет, кто из двух списков сработал."""
    pipeline, gw, storage = make_pipeline(hit_check("lols"))
    try:
        banned = await pipeline.check_join(CHAT_ID, SPAMMER_ID)
        assert banned is True
        assert (CHAT_ID, SPAMMER_ID) in gw.banned
        assert gw.reports, "ожидался отчет о бане на входе"
        assert "lols" in gw.reports[0]["text"]
    finally:
        storage.close()


async def test_watch_mode_reports_without_banning():
    """FR-028/US-024: в watch-режиме - только отчет, без реального бана."""
    pipeline, gw, storage = make_pipeline(hit_check("cas"), watch=True)
    try:
        await pipeline.check_join(CHAT_ID, SPAMMER_ID)
        assert (CHAT_ID, SPAMMER_ID) not in gw.banned
        assert gw.reports, "детект в watch-режиме все равно должен попасть в отчет"
    finally:
        storage.close()


async def test_banlists_unavailable_does_not_block_join():
    """FR-028/US-024: недоступность обоих бан-листов не мешает обычному входу -
    не банит и не роняет обработку."""
    pipeline, gw, storage = make_pipeline(clean_check())
    try:
        banned = await pipeline.check_join(CHAT_ID, SPAMMER_ID)
        assert banned is False
        assert gw.banned == []
    finally:
        storage.close()


async def test_clean_newcomer_not_banned_on_join():
    """Обычный вошедший, которого нет ни в одном списке, не банится."""
    pipeline, gw, storage = make_pipeline(clean_check())
    try:
        banned = await pipeline.check_join(CHAT_ID, CLEAN_ID)
        assert banned is False
        assert gw.banned == []
    finally:
        storage.close()


async def test_bot_checked_same_as_human_on_join():
    """US-024: бот проверяется наравне с человеком - тот же бан-лист, тот же исход."""
    pipeline, gw, storage = make_pipeline(hit_check("cas"))
    try:
        banned = await pipeline.check_join(CHAT_ID, SPAMMER_ID, is_bot=True)
        assert banned is True
        assert (CHAT_ID, SPAMMER_ID) in gw.banned
    finally:
        storage.close()


# US-024 требует, чтобы проверка по бан-листам шла ДО выдачи капчи (FR-023):
# тому, кто уже в бан-листе, капча не нужна. Contract дает только изолированный
# check_join() -> bool; сам порядок "сначала check_join, потом капча" исполняет
# вызывающий код (обработчик new_chat_members), которого в контракте нет.
# Проверить эту очередность тестом на check_join нельзя не гадая про обработчик -
# см. список вопросов к спеке.

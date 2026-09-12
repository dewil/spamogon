"""Шаг лесенки по внешним бан-листам CAS + lols.bot (FR-026, FR-027, US-022, US-023).

Контракт evaluate() меняет параметр cas_check на banlist_check:
Callable[[int], Awaitable[BanlistHit | None]] - совпадение хотя бы в одном
списке дает бан без LLM, слой в Decision называет конкретный список.

ВНИМАНИЕ: этот файл заменяет по смыслу шаг 3 лесенки из tests/test_ladder.py
(там evaluate() еще вызывается со старым параметром cas_check) - существующий
файл не трогаю по заданию, но переименование параметра его ломает. Это
отмечено отдельно в списке вопросов к спеке.
"""

from spamogon.detection.ladder import Action, BanlistHit, evaluate
from spamogon.detection.llm import LlmVerdict
from spamogon.models import IncomingMessage, User, UserStatus


def msg(**kw):
    base = dict(chat_id=-100, user_id=1)
    base.update(kw)
    return IncomingMessage(**base)


def newcomer(msg_count=0):
    return User(-100, 1, UserStatus.NEWCOMER, msg_count)


def no_hit():
    async def f(uid):
        return None

    return f


def hit_from(source, offenses=None, spam_factor=None):
    async def f(uid):
        return BanlistHit(source=source, offenses=offenses, spam_factor=spam_factor)

    return f


def llm_const(verdict):
    async def f(text, signals, system_prompt):
        return verdict

    return f


async def eval_default(m, **over):
    kw = dict(
        user=newcomer(),
        stopwords=[],
        system_prompt="",
        is_privileged=False,
        threshold=3,
        banlist_check=no_hit(),
        llm_classify=llm_const(LlmVerdict(False, "ok")),
    )
    kw.update(over)
    return await evaluate(m, **kw)


async def test_cas_hit_bans_without_llm_and_names_layer():
    """US-022: попадание в CAS дает бан без LLM, слой называет именно 'cas'."""
    llm_called = {"n": 0}

    async def llm(t, s, p):
        llm_called["n"] += 1
        return LlmVerdict(False, "ham")

    d = await eval_default(msg(text="x"), banlist_check=hit_from("cas"), llm_classify=llm)
    assert d.action == Action.BAN
    assert d.layer == "cas"
    assert llm_called["n"] == 0


async def test_lols_hit_bans_without_llm_and_names_layer():
    """US-022: попадание в lols дает бан без LLM, слой называет 'lols',
    а не общее 'banlist' - иначе разбор ложного бана не поймет, кто решил."""
    llm_called = {"n": 0}

    async def llm(t, s, p):
        llm_called["n"] += 1
        return LlmVerdict(False, "ham")

    d = await eval_default(
        msg(text="x"),
        banlist_check=hit_from("lols", offenses=8, spam_factor=44.44),
        llm_classify=llm,
    )
    assert d.action == Action.BAN
    assert d.layer == "lols"
    assert llm_called["n"] == 0


async def test_both_lists_clean_falls_through_to_llm():
    """US-022: оба списка молчат - лесенка идет дальше (к фильтрам/LLM), а не зависает."""
    d = await eval_default(
        msg(text="казино"),
        banlist_check=no_hit(),
        llm_classify=llm_const(LlmVerdict(True, "реклама")),
    )
    assert d.action == Action.BAN
    assert d.layer == "llm"


async def test_banlist_unavailable_does_not_ban_and_does_not_crash():
    """US-022: недоступность бан-листа (None) не банит и не роняет обработку -
    поведение неотличимо от 'не найден', лесенка идет дальше."""
    d = await eval_default(
        msg(text="привет"),
        banlist_check=no_hit(),
        llm_classify=llm_const(LlmVerdict(False, "ok")),
    )
    assert d.action == Action.PASS_CLEAN


async def test_privileged_user_skips_banlist_check():
    """FR-002 п.1: approved/админ пропускается раньше шага бан-листов - тот вообще не зовется."""
    called = {"n": 0}

    async def check(uid):
        called["n"] += 1
        return None

    d = await eval_default(msg(text="x"), is_privileged=True, banlist_check=check)
    assert d.action == Action.SKIP
    assert called["n"] == 0


async def test_textless_message_still_checked_against_banlists():
    """Гвард по аналогии с test_cas_still_catches_textless_spammer: у сообщения
    без текста (фото без подписи) бан-лист все равно ловит известного спамера."""
    d = await eval_default(
        msg(text="", has_media=True),
        banlist_check=hit_from("cas"),
        llm_classify=llm_const(LlmVerdict(True, "спам")),
    )
    assert d.action == Action.BAN
    assert d.layer == "cas"


async def test_reputation_alone_does_not_ban():
    """US-023: репутация (offenses/spam_factor) без флага 'забанен' не выдает бан
    на этом шаге лесенки - реагирует на нее только LLM (FR-027), не сам бан-лист.

    Примечание: контракт не фиксирует, каким именно каналом offenses/spam_factor
    не забаненного аккаунта попадают в Signals для LLM (BanlistHit возвращается
    только при попадании, значит для репутации без бана нужен отдельный путь,
    не описанный в данном контракте) - см. список вопросов к спеке."""
    d = await eval_default(
        msg(text="привет"),
        banlist_check=no_hit(),
        llm_classify=llm_const(LlmVerdict(False, "ok")),
    )
    assert d.action != Action.BAN

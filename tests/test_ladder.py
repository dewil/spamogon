from spamogon.detection.ladder import Action, evaluate
from spamogon.detection.llm import LlmVerdict
from spamogon.models import IncomingMessage, User, UserStatus


def msg(**kw):
    base = dict(chat_id=-100, user_id=1)
    base.update(kw)
    return IncomingMessage(**base)


def newcomer(msg_count=0):
    return User(-100, 1, UserStatus.NEWCOMER, msg_count)


async def cas_true(uid):
    return True


async def cas_false(uid):
    return False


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
        cas_check=cas_false,
        llm_classify=llm_const(LlmVerdict(False, "ok")),
    )
    kw.update(over)
    return await evaluate(m, **kw)


async def test_service_message_skipped():
    d = await eval_default(msg(is_service=True))
    assert d.action == Action.SKIP


async def test_privileged_skipped_without_calling_cas_or_llm():
    called = {"cas": False, "llm": False}

    async def cas(uid):
        called["cas"] = True
        return True

    async def llm(t, s, p):
        called["llm"] = True
        return LlmVerdict(True, "x")

    d = await eval_default(msg(text="spam"), is_privileged=True, cas_check=cas, llm_classify=llm)
    assert d.action == Action.SKIP
    assert called == {"cas": False, "llm": False}


async def test_approved_user_skipped():
    d = await eval_default(msg(text="hi"), user=User(-100, 1, UserStatus.APPROVED, 5))
    assert d.action == Action.SKIP


async def test_cas_match_bans_without_llm():
    llm_called = {"n": 0}

    async def llm(t, s, p):
        llm_called["n"] += 1
        return LlmVerdict(False, "ham")

    d = await eval_default(msg(text="x"), cas_check=cas_true, llm_classify=llm)
    assert d.action == Action.BAN
    assert d.layer == "cas"
    assert llm_called["n"] == 0


async def test_llm_spam_bans_with_reason_and_layer():
    d = await eval_default(msg(text="казино"), llm_classify=llm_const(LlmVerdict(True, "реклама")))
    assert d.action == Action.BAN
    assert d.layer == "llm"
    assert d.reason == "реклама"


async def test_llm_ham_passes_clean():
    d = await eval_default(msg(text="привет"), llm_classify=llm_const(LlmVerdict(False, "ok")))
    assert d.action == Action.PASS_CLEAN


async def test_llm_unavailable_fail_open():
    d = await eval_default(msg(text="?"), llm_classify=llm_const(None))
    assert d.action == Action.LLM_UNAVAILABLE


async def test_signals_computed_and_passed_to_llm():
    captured = {}

    async def llm(text, signals, prompt):
        captured["signals"] = signals
        captured["prompt"] = prompt
        return LlmVerdict(False, "ok")

    await eval_default(
        msg(text="жми http://x.io казино"),
        stopwords=["казино"],
        system_prompt="крипта",
        llm_classify=llm,
    )
    assert captured["signals"].stopword_hits == ["казино"]
    assert captured["signals"].num_links == 1
    assert captured["prompt"] == "крипта"

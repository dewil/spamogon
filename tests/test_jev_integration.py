"""FR-031 / US-027 shadow ordering, no-action-change and bootstrap gates."""
import importlib
from types import SimpleNamespace

import httpx
import pytest

from spamogon.config import Config, ConfigError, load_config
from spamogon.detection.ladder import Action, BanlistHit, evaluate
from spamogon.detection.llm import LlmVerdict
from spamogon.models import IncomingMessage, User, UserStatus
from spamogon.pipeline import Pipeline
from tests.fakes import FakeGateway

BASE = {"BOT_TOKEN": "test-placeholder", "ADMIN_CHAT_ID": "-500", "OWNER_ID": "1",
        "LLM_BASE_URL": "http://llm.invalid", "LLM_MODEL": "mock", "LLM_TOKEN": "private-llm-placeholder"}


def msg(**over):
    return IncomingMessage(**(dict(chat_id=-100, user_id=555, message_id=10,
                                   text="PRIVATE original caption", has_media=True) | over))


async def no_banlist(user_id):
    return None


class FakeShadow:
    def __init__(self, status="ok", choice="ham", events=None, record_raises=False):
        self.status = status
        self.choice = choice if status == "ok" else None
        self.events = events if events is not None else []
        self.checks = []
        self.records = []
        self.record_raises = record_raises

    async def check(self, message, signals):
        self.events.append("jev")
        self.checks.append((message, signals))
        return SimpleNamespace(status=self.status, choice=self.choice, confidence=.7,
                               model="typesafe/jev-1.13", questions_version="spam-v1", duration_ms=1, cost=None)

    def record(self, result, llm_verdict):
        self.events.append("record")
        self.records.append((result, llm_verdict))
        if self.record_raises:
            raise RuntimeError("PRIVATE observer exception")


async def eval_message(m, llm, shadow, **over):
    kw = dict(user=User(-100, 555, UserStatus.NEWCOMER, 0), stopwords=[],
              system_prompt="PRIVATE operator prompt", is_privileged=False, threshold=3,
              banlist_check=no_banlist, llm_classify=llm, jev_shadow=shadow)
    return await evaluate(m, **(kw | over))


@pytest.mark.parametrize("status,choice", [("ok", "ham"), ("ok", "spam"), ("ok", "uncertain"),
                                          ("unavailable", None), ("skipped", None)])
@pytest.mark.parametrize("llm_spam", [False, True, None])
async def test_shadow_outcomes_keep_llm_order_and_decision(status, choice, llm_spam):
    events = []
    shadow = FakeShadow(status, choice, events)
    async def llm(text, signals, prompt):
        events.append("llm")
        assert text == "PRIVATE original caption" and prompt == "PRIVATE operator prompt"
        return None if llm_spam is None else LlmVerdict(llm_spam, "original LLM reason")
    result = await eval_message(msg(), llm, shadow)
    assert events[:2] == ["jev", "llm"]
    assert len(shadow.checks) == 1 and shadow.checks[0][1].has_media is True
    expected = Action.LLM_UNAVAILABLE if llm_spam is None else Action.BAN if llm_spam else Action.PASS_CLEAN
    assert result.action == expected
    if llm_spam:
        assert result.reason == "original LLM reason" and result.layer == "llm"
    if status != "skipped":
        assert shadow.records[0][1] == ("unavailable" if llm_spam is None else "spam" if llm_spam else "ham")


@pytest.mark.parametrize("gate", ["empty", "privileged", "approved", "banlist"])
async def test_early_gates_never_call_shadow_or_llm(gate):
    shadow = FakeShadow()
    seen = []
    async def llm(*args):
        seen.append(args)
        return LlmVerdict(False, "mock")
    async def hit(user_id):
        return BanlistHit(source="cas")
    over = {"privileged": {"is_privileged": True},
            "approved": {"user": User(-100, 555, UserStatus.APPROVED, 3)},
            "banlist": {"banlist_check": hit}}.get(gate, {})
    await eval_message(msg(text="" if gate == "empty" else "synthetic"), llm, shadow, **over)
    assert shadow.checks == [] and seen == []


def pipe(storage, shadow, llm, gateway):
    storage.add_chat(chat_id=-100, topic_id=7, title="Synthetic")
    return Pipeline(storage=storage, gateway=gateway, config=load_config(BASE),
                    banlist_check=no_banlist, llm_classify=llm, jev_shadow=shadow, clock=lambda: 1000.0)


@pytest.mark.parametrize("choice", ["ham", "spam", "uncertain"])
@pytest.mark.parametrize("action", ["ban", "mute", "quarantine", "watch", "clean"])
async def test_pipeline_policy_and_trust_follow_llm_only(storage, choice, action):
    shadow = FakeShadow(choice=choice)
    async def llm(*args):
        return LlmVerdict(action != "clean", "LLM policy reason")
    gateway = FakeGateway()
    pipeline = pipe(storage, shadow, llm, gateway)
    if action == "watch":
        storage.set_watch(-100, True)
    elif action != "clean":
        storage.set_action(-100, action)
    await pipeline.handle(msg(), is_privileged=False)
    assert len(shadow.checks) == 1
    user = storage.get_or_create_user(-100, 555)
    assert user.msg_count == (1 if action == "clean" else 0)
    if action == "ban":
        assert gateway.banned == [(-100, 555)] and gateway.deleted == [(-100, 10)]
    elif action == "mute":
        assert gateway.muted == [(-100, 555)] and gateway.banned == []
    elif action == "quarantine":
        assert gateway.banned == [] and gateway.deleted == []
        assert storage.has_pending_quarantine(-100, 10)
    elif action == "watch":
        assert gateway.banned == [] and gateway.muted == [] and gateway.deleted == []
        assert len(gateway.reports) == 1
    else:
        assert gateway.banned == [] and gateway.muted == [] and gateway.deleted == []


async def test_real_observer_exception_does_not_change_llm_action_or_log_private_data(caplog):
    jev = importlib.import_module("spamogon.detection.jev")
    async def provider(message, signals):
        return jev.PublicCard("public synthetic", approved_public=True, contains_private_data=False)
    def observer(metadata):
        raise RuntimeError("PRIVATE observer exception")
    body = {"answers": {"classification": {"type": "choice", "choice": "spam", "confidence": .8,
               "probabilities": {"ham": .1, "spam": .8, "uncertain": .1}}}}
    async def llm(*args):
        return LlmVerdict(False, "ordinary")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body))) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder",
                               card_provider=provider, observer=observer)
        decision = await eval_message(msg(), llm, shadow)
    assert decision.action == Action.PASS_CLEAN
    assert "PRIVATE" not in caplog.text and "test-placeholder" not in caplog.text


def test_config_default_disabled_token_is_independent():
    config = load_config(BASE)
    assert config.jev_enabled is False and config.jev_token == ""
    assert config.jev_model == "typesafe/jev-1.13" and config.jev_timeout_s == 3.0


@pytest.mark.parametrize("flag", ["true", "false"])
def test_config_accepts_explicit_flags(flag):
    config = load_config(BASE | {"JEV_ENABLED": flag, "JEV_TOKEN": "test-placeholder"})
    assert config.jev_enabled is (flag == "true")


@pytest.mark.parametrize("flag", ["1", "yes", "TRUE", "enabled", "garbage"])
def test_config_rejects_non_contract_boolean_values(flag):
    with pytest.raises(ConfigError):
        load_config(BASE | {"JEV_ENABLED": flag, "JEV_TOKEN": "test-placeholder"})


@pytest.mark.parametrize("value", ["0", "-1", "3.01", "nan", "inf", "nonsense"])
def test_config_rejects_invalid_wall_clock_budget(value):
    with pytest.raises(ConfigError):
        load_config(BASE | {"JEV_TIMEOUT_S": value})


@pytest.mark.parametrize("value", ["0.01", "1", "3.0"])
def test_config_accepts_valid_wall_clock_budget(value):
    assert load_config(BASE | {"JEV_TIMEOUT_S": value}).jev_timeout_s == float(value)


def test_enabled_missing_token_fails_without_using_llm_token_or_revealing_it():
    with pytest.raises(ConfigError) as exc:
        load_config(BASE | {"JEV_ENABLED": "true"})
    assert "JEV_TOKEN" in str(exc.value)
    assert BASE["LLM_TOKEN"] not in str(exc.value)


@pytest.mark.parametrize("model", ["", " ", "bad\nmodel"])
def test_config_rejects_empty_or_control_character_model(model):
    with pytest.raises(ConfigError):
        load_config(BASE | {"JEV_MODEL": model})


@pytest.mark.parametrize("enabled", ["false", "true"])
async def test_bootstrap_without_provider_never_sends_even_when_enabled(enabled, caplog):
    main = importlib.import_module("spamogon.__main__")
    seen = []
    config = load_config(BASE | {"JEV_ENABLED": enabled, "JEV_TOKEN": "test-placeholder"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        shadow = main._make_jev_shadow(client, config)
        result = await shadow.check(msg(), SimpleNamespace(has_media=True))
        shadow.record(result, "ham")
    assert result.status == "skipped" and seen == []
    assert "test-placeholder" not in caplog.text and "PRIVATE" not in caplog.text


async def test_default_bootstrap_observer_structured_metadata_only(caplog):
    main = importlib.import_module("spamogon.__main__")
    jev = importlib.import_module("spamogon.detection.jev")
    config = load_config(BASE | {"JEV_ENABLED": "true", "JEV_TOKEN": "test-placeholder"})
    async def provider(message, signals):
        return jev.PublicCard("PUBLIC synthetic", approved_public=True, contains_private_data=False)
    body = {"answers": {"classification": {"type": "choice", "choice": "ham", "confidence": .8,
            "probabilities": {"ham": .8, "spam": .1, "uncertain": .1}}}}
    caplog.set_level("INFO", logger="spamogon.jev")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body))) as client:
        shadow = main._make_jev_shadow(client, config, card_provider=provider)
        result = await shadow.check(msg(), SimpleNamespace(has_media=True))
        shadow.record(result, "spam")
    records = [rec for rec in caplog.records if rec.name == "spamogon.jev"]
    assert records
    # Accept either structured extras or a JSON/formatted metadata message.
    rendered = " ".join(str(rec.__dict__) for rec in records)
    assert all(key in rendered for key in ("status", "choice", "model", "questions_version", "llm_verdict"))
    assert all(value not in rendered for value in ("PRIVATE", "PUBLIC synthetic", "test-placeholder", "private-llm-placeholder"))

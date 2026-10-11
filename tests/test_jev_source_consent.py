"""Blind FR-033 / US-030 source consent; synthetic data and mock HTTP only."""
import dataclasses
import importlib
import json
from types import SimpleNamespace

import httpx
import pytest

from spamogon.config import ConfigError, load_config
from spamogon.detection import jev

APPROVED = -1001234567890
OTHER = -1001234567891
BASE = {"BOT_TOKEN": "test-placeholder", "ADMIN_CHAT_ID": "-500", "OWNER_ID": "1",
        "LLM_BASE_URL": "https://llm.invalid/v1", "LLM_MODEL": "mock", "LLM_TOKEN": "llm-placeholder"}


def contract(name):
    symbol = getattr(jev, name, None)
    assert callable(symbol), f"Missing public contract {name}"
    return symbol


def provider(ids=(APPROVED,)):
    return contract("SourceApprovedCardProvider")(ids)


def message(**over):
    return SimpleNamespace(**(dict(chat_id=APPROVED, text="Synthetic item caption", has_media=True,
        author_name="PRIVATE author marker", author_username="PRIVATE username marker", user_id=555,
        message_id=999, reply_to_text="PRIVATE reply marker", topic_id=987) | over))


def approved_card(**over):
    return contract("OwnerApprovedCard")(**(dict(text="Synthetic item caption", rules="", has_media=True,
                       owner_export_approved=True, contains_sensitive_data=False) | over))


def valid_response():
    return {"answers": {"classification": {"type": "choice", "choice": "ham", "confidence": .8,
            "probabilities": {"ham": .8, "spam": .1, "uncertain": .1}}}}


def test_owner_card_is_separate_dataclass_with_deny_defaults():
    cls = contract("OwnerApprovedCard")
    assert dataclasses.is_dataclass(cls) and cls is not jev.PublicCard
    value = cls("synthetic")
    assert [f.name for f in dataclasses.fields(value)] == ["text", "rules", "has_media", "owner_export_approved", "contains_sensitive_data"]
    assert value.rules == "" and value.has_media is False
    assert value.owner_export_approved is False and value.contains_sensitive_data is True
    assert not hasattr(value, "approved_public")


@pytest.mark.parametrize("ids", [[APPROVED], {APPROVED}, str(APPROVED), (APPROVED, APPROVED),
                                  (True,), (False,), (0,), (1,), (-2**63 - 1,), ("-1",), (1.0,)])
def test_provider_rejects_invalid_constructor_ids_safely(ids):
    with pytest.raises(ValueError) as exc:
        provider(ids)
    assert str(APPROVED) not in str(exc.value)
    assert "-9223372036854775809" not in str(exc.value)


@pytest.mark.parametrize("ids", [(), (APPROVED,), (APPROVED, OTHER), (-2**63,)])
def test_provider_valid_tuple_ids(ids):
    assert callable(provider(ids))


@pytest.mark.parametrize("over", [
    {"chat_id": OTHER}, {"chat_id": str(APPROVED)}, {"chat_id": float(APPROVED)}, {"chat_id": True},
    {"text": None}, {"text": 1}, {"text": ""}, {"text": " \r\n\t "}, {"text": "x" * 4001},
    {"has_media": 1}, {"has_media": 0}, {"has_media": "true"}, {"has_media": None},
])
async def test_provider_denies_mismatched_ids_invalid_text_or_media_types(over, caplog):
    result = await provider()(message(**over), SimpleNamespace(raw="PRIVATE signal marker"))
    assert result is None
    assert "PRIVATE" not in caplog.text


SENSITIVE = ["mail synthetic@example.invalid", "contact @synthetic_user", "contact @abcde",
             "+7 (000) 123-45-67", "0000000000", "tel 00 00 00 00 00",
             "https://synthetic:placeholder@example.invalid/path", "https://name@example.invalid/path",
             "Bearer synthetic-placeholder", "token=synthetic-placeholder", "api_key=synthetic-placeholder",
             "password=synthetic-placeholder", "secret=synthetic-placeholder",
             "sk-" + "x" * 20, "VLESS://synthetic", "vmess://synthetic", "TROJAN://synthetic",
             "ss://synthetic", "WIREGUARD://synthetic"]


@pytest.mark.parametrize("text", SENSITIVE)
async def test_provider_rejects_synthetic_sensitive_patterns_without_logging(text, caplog):
    assert await provider()(message(text=text), None) is None
    assert text not in caplog.text


@pytest.mark.parametrize("code", [n for n in range(32) if n not in (9, 10, 13)] + [127])
async def test_provider_rejects_forbidden_ascii_controls(code):
    assert await provider()(message(text="Synthetic" + chr(code) + "caption"), None) is None


@pytest.mark.parametrize("text", ["  Synthetic caption\nwith\ttabs\rand whitespace  ", "x" * 4000,
                                  "short @abcd mention", "item 123456789", "sk-" + "x" * 19])
@pytest.mark.parametrize("has_media", [True, False])
async def test_provider_keeps_allowed_text_exact_and_ignores_all_metadata(text, has_media):
    result = await provider()(message(text=text, has_media=has_media),
                              SimpleNamespace(text="PRIVATE signals", rules="PRIVATE prompt", has_media=not has_media))
    assert isinstance(result, contract("OwnerApprovedCard"))
    assert dataclasses.asdict(result) == dict(text=text, rules="", has_media=has_media,
                                            owner_export_approved=True, contains_sensitive_data=False)


@pytest.mark.parametrize("flag,value", [("owner_export_approved", 1), ("owner_export_approved", "true"),
                                        ("owner_export_approved", False), ("contains_sensitive_data", 0),
                                        ("contains_sensitive_data", "false"), ("contains_sensitive_data", True)])
async def test_owner_gate_requires_identity_flags_without_http(flag, value):
    seen = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        result = await jev.classify(approved_card(**{flag: value}), client=client, token="test-placeholder")
    assert result.status == "skipped" and result.choice is None and seen == []


@pytest.mark.parametrize("over", [{"text": 1}, {"text": ""}, {"text": "x" * 4001},
                                  {"rules": 1}, {"rules": "x" * 4001}, {"has_media": 1}])
async def test_owner_gate_validates_exact_types_and_lengths(over):
    seen = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        result = await jev.classify(approved_card(**over), client=client, token="test-placeholder")
    assert result.status == "skipped" and seen == []


@pytest.mark.parametrize("has_media,visibility", [(True, "attachment contents unavailable"), (False, "no attachment")])
async def test_owner_card_http_projection_has_no_private_metadata(has_media, visibility):
    seen = []
    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=valid_response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder", card_provider=provider())
        result = await shadow.check(message(has_media=has_media), SimpleNamespace(raw="PRIVATE signals"))
    assert result.status == "ok" and len(seen) == 1
    assert seen[0]["state"] == dict(text="Synthetic item caption", rules="", has_media=has_media, media_visibility=visibility)
    serialized = json.dumps(seen[0])
    assert "PRIVATE" not in serialized and str(APPROVED) not in serialized
    assert "author_name" not in serialized and "reply_to_text" not in serialized


async def test_public_card_gate_retains_default_deny_and_explicit_public_acceptance():
    seen = []
    def handler(req):
        seen.append(req)
        return httpx.Response(200, json=valid_response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        denied = await jev.classify(jev.PublicCard("synthetic"), client=client, token="test-placeholder")
        accepted = await jev.classify(jev.PublicCard("synthetic", approved_public=True, contains_private_data=False),
                                      client=client, token="test-placeholder")
    assert denied.status == "skipped" and accepted.status == "ok" and len(seen) == 1


@pytest.mark.parametrize("value,expected", [(None, ()), ("", ()), (str(APPROVED), (APPROVED,)),
                                          (f" {APPROVED} , {OTHER} ", (APPROVED, OTHER)),
                                          (str(-2**63), (-2**63,))])
def test_config_accepts_source_list_without_enabling_jev(value, expected):
    env = BASE if value is None else BASE | {"JEV_APPROVED_CHAT_IDS": value}
    config = load_config(env)
    assert config.jev_approved_chat_ids == expected and config.jev_enabled is False


@pytest.mark.parametrize("value", ["1", "0", "-0", "+1", "-01", "--1", "-1.0", "-1e3", "true",
                                   "-1,", ",-1", "-1,, -2", "-1,-1", "-9223372036854775809", "-1 PRIVATE_INVALID_MARKER"])
def test_config_rejects_bad_source_id_list_without_echoing_values(value):
    with pytest.raises(ConfigError) as exc:
        load_config(BASE | {"JEV_APPROVED_CHAT_IDS": value})
    assert "PRIVATE_INVALID_MARKER" not in str(exc.value)
    assert "-9223372036854775809" not in str(exc.value)


@pytest.mark.parametrize("enabled,ids,expected", [(False, (APPROVED,), "skipped"), (True, (), "skipped"),
                                                (True, (APPROVED,), "ok")])
async def test_factory_installs_source_policy_only_when_enabled_and_nonempty(enabled, ids, expected):
    main = importlib.import_module("spamogon.__main__")
    config = load_config(BASE | {"JEV_ENABLED": str(enabled).lower(), "JEV_TOKEN": "test-placeholder",
                                "JEV_APPROVED_CHAT_IDS": ",".join(map(str, ids))})
    seen = []
    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=valid_response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        shadow = main._make_jev_shadow(client, config)
        result = await shadow.check(message(), None)
        other = await shadow.check(message(chat_id=OTHER), None)
    assert result.status == expected and other.status == "skipped"
    assert len(seen) == (1 if expected == "ok" else 0)


async def test_disabled_factory_does_not_even_construct_source_provider(monkeypatch):
    main = importlib.import_module("spamogon.__main__")
    factory = contract("SourceApprovedCardProvider")
    def forbidden(*args, **kwargs):
        pytest.fail("Disabled Jev must not construct source policy")
    monkeypatch.setattr(jev, "SourceApprovedCardProvider", forbidden)
    if getattr(main, "SourceApprovedCardProvider", None) is factory:
        monkeypatch.setattr(main, "SourceApprovedCardProvider", forbidden)
    config = load_config(BASE | {"JEV_APPROVED_CHAT_IDS": str(APPROVED)})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: pytest.fail("unexpected HTTP"))) as client:
        shadow = main._make_jev_shadow(client, config)
        assert (await shadow.check(message(), None)).status == "skipped"


async def test_explicit_injected_provider_retains_compatibility_over_source_default():
    main = importlib.import_module("spamogon.__main__")
    config = load_config(BASE | {"JEV_ENABLED": "true", "JEV_TOKEN": "test-placeholder",
                                "JEV_APPROVED_CHAT_IDS": str(APPROVED)})
    seen = []
    async def explicit(msg, signals):
        return jev.PublicCard("PUBLIC injected synthetic", approved_public=True, contains_private_data=False)
    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=valid_response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        shadow = main._make_jev_shadow(client, config, card_provider=explicit)
        result = await shadow.check(message(chat_id=OTHER), None)
    assert result.status == "ok" and seen[0]["state"]["text"] == "PUBLIC injected synthetic"


@pytest.mark.parametrize("text", ["SYNTHETIC@EXAMPLE.INVALID", "BEARER synthetic-placeholder",
                                  "Bearer\t synthetic-placeholder", "TOKEN= synthetic-placeholder",
                                  "API_KEY=synthetic-placeholder", "PASSWORD= synthetic-placeholder",
                                  "SECRET=synthetic-placeholder", "prefixSK-" + "X" * 20])
async def test_sensitive_markers_are_case_insensitive_and_allow_value_whitespace(text):
    assert await provider()(message(text=text), None) is None


@pytest.mark.parametrize("text", ["Bearer", "Bearer   ", "token=", "api_key= ", "password=\t", "secret=\n",
                                  "mytoken=synthetic-placeholder", "myBearer synthetic-placeholder"])
async def test_empty_credentials_and_non_word_boundary_markers_are_not_overblocked(text):
    result = await provider()(message(text=text), None)
    assert result is not None and result.text == text

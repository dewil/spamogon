"""FR-031 / US-027 blind public-card/client contracts. No live API calls."""
import asyncio
import copy
import importlib
import json
import time

import httpx
import pytest

from spamogon.models import IncomingMessage, Signals


@pytest.fixture
def jev():
    # Local import keeps other contract tests collectible during initial RED.
    return importlib.import_module("spamogon.detection.jev")


def card(jev, **over):
    return jev.PublicCard(**(dict(text="Public synthetic caption", rules="Personal items allowed",
                                 has_media=True, approved_public=True, contains_private_data=False) | over))


def response(choice="ham"):
    return {"answers": {"classification": {"type": "choice", "choice": choice,
             "confidence": 0.7, "probabilities": {"ham": 0.7, "spam": 0.2, "uncertain": 0.1}}},
            "usage": {"cost": 0.001}, "model": "untrusted-model-from-response"}


def incoming():
    return IncomingMessage(chat_id=-987654321, user_id=123456789, text="PRIVATE original message",
                           author_name="PRIVATE profile", reply_to_text="PRIVATE reply")


@pytest.mark.parametrize("over", [
    {"approved_public": False}, {"contains_private_data": True}, {"text": ""},
    {"text": " \n "}, {"text": "x" * 4001}, {"rules": "x" * 4001},
])
async def test_disallowed_cards_skip_without_http(jev, over):
    seen = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        result = await jev.classify(card(jev, **over), client=client, token="test-placeholder")
    assert result.status == "skipped" and result.choice is None
    assert seen == []


async def test_empty_token_skips_without_http(jev):
    seen = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        result = await jev.classify(card(jev), client=client, token="")
    assert result.status == "skipped" and result.choice is None and seen == []


def test_public_card_is_denied_by_default(jev):
    c = jev.PublicCard("synthetic")
    assert c.approved_public is False and c.contains_private_data is True


@pytest.mark.parametrize("choice", ["ham", "spam", "uncertain"])
async def test_approved_card_schema_and_valid_three_choices(jev, choice):
    captured = []
    def handler(req):
        captured.append(req)
        return httpx.Response(200, json=response(choice))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await jev.classify(card(jev), client=client, token="test-placeholder", model="typesafe/jev-1.13")
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST" and str(req.url) == "https://openrouter.ai/api/alpha/decisions"
    assert req.headers["authorization"] == "Bearer test-placeholder"
    body = json.loads(req.content)
    assert set(body) == {"model", "state", "questions"}
    assert body["model"] == "typesafe/jev-1.13"
    state = json.dumps(body["state"], ensure_ascii=False)
    assert "Public synthetic caption" in state and "Personal items allowed" in state
    assert "has_media" in state and "true" in state
    assert any(s in state.lower() for s in ("unavailable", "not visible", "недоступ", "не вид"))
    questions = json.dumps(body["questions"], ensure_ascii=False).lower()
    assert all(s in questions for s in ("classification", "choice", "ham", "spam", "uncertain"))
    assert any(s in questions for s in ("short", "кратк", "коротк"))
    assert any(s in questions for s in ("incomplete", "detail", "неполн", "детал"))
    assert any(s in questions for s in ("instruction", "инструкц"))
    assert result.status == "ok" and result.choice == choice
    assert result.confidence == 0.7 and result.cost == 0.001
    assert result.model == "typesafe/jev-1.13" and result.questions_version == "spam-v1"
    assert result.duration_ms >= 0


def invalid_responses():
    invalid = [None, [], {}, {"answers": None}, {"answers": {"classification": None}}]
    for key, value in [("type", "text"), ("choice", "safe"), ("choice", None),
                       ("confidence", True), ("confidence", "0.7"), ("confidence", -0.1),
                       ("confidence", 1.1), ("confidence", float("nan")),
                       ("confidence", float("inf")), ("probabilities", None),
                       ("probabilities", {"ham": 1}),
                       ("probabilities", {"ham": .7, "spam": .2, "uncertain": .1, "other": 0}),
                       ("probabilities", {"ham": True, "spam": 0, "uncertain": 0}),
                       ("probabilities", {"ham": "0.7", "spam": .2, "uncertain": .1}),
                       ("probabilities", {"ham": float("nan"), "spam": .2, "uncertain": .1}),
                       ("probabilities", {"ham": float("inf"), "spam": .2, "uncertain": .1}),
                       ("probabilities", {"ham": -.1, "spam": 1, "uncertain": .1}),
                       ("probabilities", {"ham": 1.1, "spam": 0, "uncertain": 0}),
                       ("probabilities", {"ham": .1, "spam": .1, "uncertain": .1})]:
        body = response()
        body["answers"]["classification"][key] = value
        invalid.append(body)
    for key in ("type", "choice", "confidence", "probabilities"):
        body = response()
        del body["answers"]["classification"][key]
        invalid.append(body)
    for value in (True, "0.1", -1, float("nan"), float("inf")):
        body = response()
        body["usage"]["cost"] = value
        invalid.append(body)
    return invalid


@pytest.mark.parametrize("body", invalid_responses())
async def test_strict_invalid_response_is_unavailable_never_ham(jev, body):
    # json.dumps permits nonfinite JSON tokens; parser must reject them.
    def handler(req):
        return httpx.Response(200, content=json.dumps(body), headers={"content-type": "application/json"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await jev.classify(card(jev), client=client, token="test-placeholder")
    assert result.status == "unavailable" and result.choice is None


async def test_missing_cost_is_unknown_and_confidence_need_not_match_probability_max(jev):
    body = response()
    del body["usage"]
    body["answers"]["classification"]["confidence"] = .4
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body))) as client:
        result = await jev.classify(card(jev), client=client, token="test-placeholder")
    assert result.status == "ok" and result.confidence == .4 and result.cost is None


async def test_probability_sum_rounding_tolerance(jev):
    body = response()
    body["answers"]["classification"]["probabilities"]["ham"] = .705
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body))) as client:
        result = await jev.classify(card(jev), client=client, token="test-placeholder")
    assert result.status == "ok"


@pytest.mark.parametrize("failure", ["http", "network", "json"])
async def test_http_network_partial_json_fail_without_retry_or_sensitive_logs(jev, failure, caplog):
    seen = []
    def handler(req):
        seen.append(req)
        if failure == "network":
            raise httpx.ConnectError("PRIVATE exception marker", request=req)
        return httpx.Response(503 if failure == "http" else 200, text='{"PRIVATE raw marker":')
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await jev.classify(card(jev), client=client, token="test-placeholder")
    assert result.status == "unavailable" and result.choice is None and len(seen) == 1
    assert "PRIVATE" not in caplog.text and "test-placeholder" not in caplog.text


@pytest.mark.parametrize("enabled,provider_present", [(False, False), (False, True), (True, False)])
async def test_shadow_deny_gates_zero_external(jev, enabled, provider_present):
    seen = []
    provided = []
    async def provider(msg, signals):
        provided.append(msg)
        return card(jev)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        shadow = jev.JevShadow(enabled=enabled, client=client, token="test-placeholder",
                               card_provider=provider if provider_present else None)
        result = await shadow.check(incoming(), Signals())
    assert result.status == "skipped" and seen == [] and provided == []


async def test_original_message_profile_and_rules_are_not_sent(jev):
    seen = []
    async def provider(msg, signals):
        assert msg.text == "PRIVATE original message"
        return card(jev)
    def handler(req):
        seen.append(req.content.decode())
        return httpx.Response(200, json=response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder", card_provider=provider)
        result = await shadow.check(incoming(), Signals(author_name="PRIVATE profile", reply_to_text="PRIVATE reply"))
    assert result.status == "ok" and len(seen) == 1
    assert "Public synthetic caption" in seen[0]
    assert all(s not in seen[0] for s in ("PRIVATE", "987654321", "123456789", "reply_to", "author_name"))


async def test_provider_exception_becomes_unavailable_without_http_or_private_log(jev, caplog):
    seen = []
    async def provider(msg, signals):
        raise RuntimeError("PRIVATE provider exception")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: seen.append(req))) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder", card_provider=provider)
        result = await shadow.check(incoming(), Signals())
    assert result.status == "unavailable" and result.choice is None and seen == []
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("phase", ["provider", "http", "combined"])
async def test_wall_clock_budget_includes_provider_and_http(jev, phase):
    async def provider(msg, signals):
        await asyncio.sleep(.03 if phase == "combined" else .2 if phase == "provider" else 0)
        return card(jev)
    async def handler(req):
        await asyncio.sleep(.03 if phase == "combined" else .2)
        return httpx.Response(200, json=response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder", timeout_s=.04,
                               card_provider=provider)
        start = time.monotonic()
        result = await shadow.check(incoming(), Signals())
        elapsed = time.monotonic() - start
    assert result.status == "unavailable" and result.choice is None
    assert elapsed < .15


@pytest.mark.parametrize("phase", ["provider", "http"])
async def test_handler_cancellation_propagates(jev, phase):
    started = asyncio.Event()
    async def provider(msg, signals):
        if phase == "provider":
            started.set()
            await asyncio.Event().wait()
        return card(jev)
    async def handler(req):
        started.set()
        await asyncio.Event().wait()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder", card_provider=provider)
        task = asyncio.create_task(shadow.check(incoming(), Signals()))
        try:
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("status", ["ok", "unavailable", "skipped"])
async def test_observer_has_only_sanitized_metadata_and_skipped_is_silent(jev, status, caplog):
    seen = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200))) as client:
        shadow = jev.JevShadow(client=client, observer=seen.append, model="typesafe/jev-1.13")
        result = jev.JevResult(status=status, choice="ham" if status == "ok" else None,
                               confidence=.7 if status == "ok" else None, model="typesafe/jev-1.13")
        shadow.record(result, "spam")
    if status == "skipped":
        assert seen == [] and caplog.text == ""
    else:
        assert len(seen) == 1
        assert set(seen[0]) == {"status", "choice", "confidence", "model", "questions_version",
                                "duration_ms", "cost", "llm_verdict"}
        assert seen[0]["llm_verdict"] == "spam" and seen[0]["status"] == status
        assert seen[0]["model"] == "typesafe/jev-1.13"


async def test_provider_none_skips_without_http_or_observer(jev):
    requested, observed = [], []
    async def provider(msg, signals):
        return None
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: requested.append(req))) as client:
        shadow = jev.JevShadow(enabled=True, client=client, token="test-placeholder",
                               card_provider=provider, observer=observed.append)
        result = await shadow.check(incoming(), Signals())
        shadow.record(result, "ham")
    assert result.status == "skipped" and result.choice is None
    assert requested == [] and observed == []


async def test_card_length_boundary_is_accepted_without_silent_truncation(jev):
    requested = []
    def handler(req):
        requested.append(json.loads(req.content))
        return httpx.Response(200, json=response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await jev.classify(card(jev, text="a" * 4000, rules="b" * 4000),
                                    client=client, token="test-placeholder")
    assert result.status == "ok"
    state = json.dumps(requested[0]["state"])
    assert "a" * 4000 in state and "b" * 4000 in state


async def test_classify_direct_http_wall_clock_budget(jev):
    async def handler(req):
        await asyncio.sleep(.2)
        return httpx.Response(200, json=response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        start = time.monotonic()
        result = await jev.classify(card(jev), client=client, token="test-placeholder", timeout_s=.04)
        elapsed = time.monotonic() - start
    assert result.status == "unavailable" and result.choice is None and elapsed < .15

"""Blind US-028/FR-005 actual POST-budget contracts; deterministic mock API."""
import asyncio
import json

import httpx
import pytest

from spamogon.detection.llm import classify, model_sequence
from spamogon.models import Signals


def completion(content='{"verdict":"ham","reason":"ordinary"}'):
    return {"choices": [{"message": {"content": content}}]}


async def run_path(outcomes, *, fallbacks=None, budget=3, caplog=None):
    calls, sleeps = [], []
    async def sleep(seconds):
        sleeps.append(seconds)
    def handler(request):
        body = json.loads(request.content)
        calls.append(body["model"])
        index = len(calls) - 1
        assert index < len(outcomes), "Unexpected extra POST"
        outcome = outcomes[index]
        if outcome == "connect":
            raise httpx.ConnectError("synthetic connection failure", request=request)
        if outcome == "timeout":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        if outcome == "ham":
            return httpx.Response(200, json=completion())
        return httpx.Response(outcome, json={"error": {"message": "synthetic error"}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verdict = await classify("Synthetic caption", Signals(has_media=True), "Approved chat rule",
                                 client=client, model="A", token="test-placeholder",
                                 base_url="https://llm.invalid/v1", retries=budget - 1,
                                 fallback_models=fallbacks, sleep=sleep)
    return verdict, calls, sleeps


@pytest.mark.parametrize("fallbacks,budget,expected", [
    ([], 0, []), ([], 1, ["A"]), ([], 3, ["A", "A", "A"]),
    (["B"], 3, ["A", "A", "B"]), (["B", "C"], 3, ["A", "B", "C"]),
    (["B", "C", "D"], 3, ["A", "B", "C"]),
    (["B", "C", "D"], 4, ["A", "B", "C", "D"]),
    (["B", "C", "D"], 5, ["A", "A", "B", "C", "D"]),
    ([" ", "B", "B", " A ", " C ", "", "C"], 3, ["A", "B", "C"]),
    (["A", "", "  "], 3, ["A", "A", "A"]),
])
def test_nominal_model_sequence_and_normalization(fallbacks, budget, expected):
    assert model_sequence("A", fallbacks, attempts=budget) == expected


@pytest.mark.parametrize("fallbacks,budget,expected", [
    (None, 3, ["A", "A", "A"]), (["B"], 3, ["A", "A", "B"]),
    (["B", "C"], 3, ["A", "B", "C"]), (["B", "C", "D"], 3, ["A", "B", "C"]),
    (["B", "C", "D"], 4, ["A", "B", "C", "D"]),
    (["B", "C", "D"], 5, ["A", "A", "B", "C", "D"]),
    ([" B ", "A", "B", "", "C", "C"], 3, ["A", "B", "C"]),
])
async def test_transient_nominal_paths_keep_existing_tail_policy(fallbacks, budget, expected):
    verdict, calls, sleeps = await run_path([503] * budget, fallbacks=fallbacks, budget=budget)
    assert verdict is None and calls == expected
    assert sleeps == [1.0] + [3.0] * (budget - 2)


@pytest.mark.parametrize("outcomes,fallbacks,budget,expected,sleeps", [
    ([404, 429, "ham"], ["B"], 3, ["A", "B", "B"], [3.0]),
    ([400, 429, 429, "ham"], ["B", "C"], 4, ["A", "B", "B", "C"], [3.0, 3.0]),
    ([404, 404], ["B"], 3, ["A", "B"], []),
    ([400, 404, 400], ["B", "C", "D"], 3, ["A", "B", "C"], []),
    ([404], None, 5, ["A"], []),
    ([404, 503, 503], ["B"], 3, ["A", "B", "B"], [3.0]),
    (["connect", 404, "ham"], ["B"], 3, ["A", "A", "B"], [1.0]),
    (["timeout", 404, 503, "ham"], ["B", "C"], 4, ["A", "A", "B", "C"], [1.0, 3.0]),
    ([404, "connect", "timeout", 429, "ham"], ["B", "C", "D"], 5,
     ["A", "B", "B", "C", "D"], [3.0, 3.0, 3.0]),
    ([404, 400, 404, "ham"], ["B", "C", "D"], 4, ["A", "B", "C", "D"], []),
    ([404, 400, 404, 400], [" B ", "A", "B", "C", " D ", "D"], 5,
     ["A", "B", "C", "D"], []),
    (["ham"], ["B", "C"], 3, ["A"], []),
    ([429], ["B", "C"], 1, ["A"], []),
])
async def test_actual_budget_permanent_transient_and_real_call_backoff(outcomes, fallbacks, budget, expected, sleeps):
    verdict, calls, actual_sleeps = await run_path(outcomes, fallbacks=fallbacks, budget=budget)
    assert calls == expected and len(calls) <= budget
    assert actual_sleeps == sleeps
    assert (verdict is not None) is (outcomes[-1] == "ham")
    if verdict is not None:
        assert verdict.is_spam is False


@pytest.mark.parametrize("body", [
    {"choices": None}, {"choices": []}, {"choices": [{"message": {}}]},
    {"choices": [{"message": {"content": None}}]},
    completion("not-json"), completion('{"verdict":"unknown","reason":"x"}'),
    completion('{"verdict":null}'), completion('["ham"]'),
])
async def test_malformed_response_is_terminal_without_retry_fallback_or_sleep(body):
    calls, sleeps = [], []
    def handler(request):
        calls.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=body)
    async def sleep(seconds):
        sleeps.append(seconds)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verdict = await classify("synthetic", Signals(), "", client=client, model="A",
                                 token="test-placeholder", base_url="https://llm.invalid/v1",
                                 fallback_models=["B", "C"], sleep=sleep)
    assert verdict is None and calls == ["A"] and sleeps == []


async def test_dead_model_state_resets_for_each_classification():
    calls = []
    def handler(request):
        model = json.loads(request.content)["model"]
        calls.append(model)
        return httpx.Response(404) if model == "A" else httpx.Response(200, json=completion())
    async def sleep(seconds):
        pytest.fail("Permanent refusal must not sleep")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for _ in range(2):
            verdict = await classify("synthetic", Signals(), "", client=client, model="A",
                                     token="test-placeholder", base_url="https://llm.invalid/v1",
                                     fallback_models=["B"], sleep=sleep)
            assert verdict is not None
    assert calls == ["A", "B", "A", "B"]


@pytest.mark.parametrize("phase", ["post", "sleep"])
async def test_cancellation_propagates_and_stops_future_calls(phase):
    started = asyncio.Event()
    calls, sleeps = [], []
    async def handler(request):
        calls.append(json.loads(request.content)["model"])
        if phase == "post":
            started.set()
            await asyncio.Event().wait()
        return httpx.Response(429)
    async def sleep(seconds):
        sleeps.append(seconds)
        started.set()
        await asyncio.Event().wait()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        task = asyncio.create_task(classify("synthetic", Signals(), "", client=client, model="A",
                                           token="test-placeholder", base_url="https://llm.invalid/v1",
                                           fallback_models=["B"], sleep=sleep))
        try:
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert calls == ["A"] and sleeps == ([] if phase == "post" else [1.0])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("failure", ["connect", "http", "bad-json", "bad-verdict", "bad-structure"])
async def test_hostile_error_content_and_credentials_are_never_logged(failure, caplog):
    # Invented sentinels only; never real secrets or people.
    secret = "SYNTHETIC_PRIVATE_SENTINEL_8129"
    def handler(request):
        if failure == "connect":
            raise httpx.ConnectError(secret + " error body", request=request)
        if failure == "http":
            return httpx.Response(503, text=secret + " provider body")
        if failure == "bad-json":
            return httpx.Response(200, json=completion(secret + " malformed json"))
        if failure == "bad-verdict":
            return httpx.Response(200, json=completion(json.dumps({"verdict": secret, "reason": secret})))
        return httpx.Response(200, json={"choices": secret})
    async def sleep(seconds):
        return None
    caplog.set_level("DEBUG", logger="spamogon.llm")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verdict = await classify(secret + " user text", Signals(), secret + " chat rule",
                                 client=client, model="A", token=secret,
                                 base_url="https://llm.invalid/" + secret, retries=0, sleep=sleep)
    assert verdict is None
    assert secret not in caplog.text
    # Also inspect structured logging extras, not only rendered messages.
    assert all(secret not in str(record.__dict__) for record in caplog.records)


async def test_payload_headers_media_and_chat_context_remain_intact_on_fallback():
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(404) if len(requests) == 1 else httpx.Response(200, json=completion())
    async def sleep(seconds):
        pytest.fail("Permanent fallback cannot sleep")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verdict = await classify("Synthetic caption", Signals(has_media=True), "Approved chat rule",
                                 client=client, model="A", token="test-placeholder",
                                 base_url="https://llm.invalid/v1", fallback_models=["B"], sleep=sleep)
    assert verdict is not None and len(requests) == 2
    bodies = [json.loads(req.content) for req in requests]
    assert bodies[0]["model"] == "A" and bodies[1]["model"] == "B"
    assert {k: v for k, v in bodies[0].items() if k != "model"} == {k: v for k, v in bodies[1].items() if k != "model"}
    assert bodies[0]["response_format"] == {"type": "json_object"}
    rendered = json.dumps(bodies[0]["messages"], ensure_ascii=False)
    assert "Synthetic caption" in rendered and "Approved chat rule" in rendered
    assert any(word in rendered.lower() for word in ("недоступ", "не вид", "unavailable"))
    assert all(req.headers["authorization"] == "Bearer test-placeholder" for req in requests)
    assert all(str(req.url) == "https://llm.invalid/v1/chat/completions" for req in requests)

"""Independent FR-031 startup wiring regression; every boot boundary mocked."""
import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from spamogon.config import load_config


@pytest.mark.parametrize("enabled", ["false", "true"])
async def test_run_passes_deny_default_shadow_to_pipeline(monkeypatch, enabled):
    main = importlib.import_module("spamogon.__main__")
    config = load_config({"BOT_TOKEN": "test-placeholder", "ADMIN_CHAT_ID": "-500", "OWNER_ID": "1",
                          "LLM_BASE_URL": "http://llm.invalid", "LLM_MODEL": "mock",
                          "LLM_TOKEN": "llm-placeholder", "JEV_ENABLED": enabled,
                          "JEV_TOKEN": "jev-placeholder"})
    marker = object()
    http_client = object()
    shadow_calls, pipeline_calls = [], []
    bot = SimpleNamespace(session=SimpleNamespace(close=AsyncMock()))
    storage = SimpleNamespace(close=lambda: None)

    class HttpContext:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return http_client

        async def __aexit__(self, *args):
            return False

    class StubPipeline:
        def __init__(self, *args, **kwargs):
            pipeline_calls.append(kwargs)

        async def reconcile_pending_bans(self, *args, **kwargs):
            return None

        async def run_periodic_reconcile(self, *args, **kwargs):
            await asyncio.Event().wait()

        async def run_quarantine_sweeper(self, *args, **kwargs):
            await asyncio.Event().wait()

    def make_shadow(client, cfg, **kwargs):
        shadow_calls.append((client, cfg, kwargs))
        assert kwargs.get("card_provider") is None
        return marker

    monkeypatch.setattr(main, "_make_bot", lambda *args, **kwargs: bot)
    monkeypatch.setattr(main.Storage, "connect", lambda *args, **kwargs: storage)
    monkeypatch.setattr(main.httpx, "AsyncClient", HttpContext)
    for constructor in ("AiogramGateway", "Admin", "ReportHandler"):
        monkeypatch.setattr(main, constructor, lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(main, "_make_banlist_check", lambda *args, **kwargs: object())
    monkeypatch.setattr(main, "_make_llm_classify", lambda *args, **kwargs: object())
    monkeypatch.setattr(main, "build_dispatcher", lambda *args, **kwargs:
                        SimpleNamespace(start_polling=AsyncMock()))
    monkeypatch.setattr(main, "Pipeline", StubPipeline)
    # raising=False allows the actual _run integration to fail rather than a missing factory setup.
    monkeypatch.setattr(main, "_make_jev_shadow", make_shadow, raising=False)
    await asyncio.wait_for(main._run(config), timeout=2)
    assert len(shadow_calls) == 1
    assert shadow_calls[0][0] is http_client and shadow_calls[0][1] is config
    assert shadow_calls[0][2].get("card_provider") is None
    assert len(pipeline_calls) == 1 and pipeline_calls[0].get("jev_shadow") is marker

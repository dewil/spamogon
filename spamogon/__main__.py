"""Точка входа: сборка зависимостей и запуск long-polling (FR-014).

Все секреты - из окружения (config). Исходящие (Telegram, CAS, lols, LLM) идут через
HTTPS_PROXY, если задан. Состояние - в SQLite,
рестарт не теряет данные (NFR-003).
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession

from .admin import Admin
from .config import Config, ConfigError, load_config
from .detection import banlists, cas, jev, llm, lols
from .detection.llm import LlmVerdict
from .handlers.bot import build_dispatcher
from .handlers.telegram_gateway import AiogramGateway
from .models import Signals
from .participant import ReportHandler
from .pipeline import Pipeline
from .storage import Storage

log = logging.getLogger("spamogon")


def _make_bot(config: Config) -> Bot:
    session = AiohttpSession(proxy=config.https_proxy) if config.https_proxy else None
    return Bot(token=config.bot_token, session=session)


def _make_banlist_check(client: httpx.AsyncClient):
    async def check(user_id: int):
        return await banlists.check_banlists(
            user_id,
            cas=lambda uid: cas.cas_check(uid, client),
            lols=lambda uid: lols.lols_check(uid, client),
        )

    return check


def _make_llm_classify(client: httpx.AsyncClient, config: Config):
    async def llm_classify(text: str, signals: Signals, system_prompt: str) -> LlmVerdict | None:
        return await llm.classify(
            text,
            signals,
            system_prompt,
            client=client,
            model=config.llm_model,
            token=config.llm_token,
            base_url=config.llm_base_url,
            fallback_models=config.llm_fallback_models,
        )

    return llm_classify


def _make_jev_shadow(client: httpx.AsyncClient, config: Config, *, card_provider=None, observer=None):
    # Без списка явно разрешенных источников сохраняется default deny.
    if card_provider is None and config.jev_enabled and config.jev_approved_chat_ids:
        card_provider = jev.SourceApprovedCardProvider(config.jev_approved_chat_ids)
    return jev.JevShadow(
        enabled=config.jev_enabled, client=client, token=config.jev_token,
        model=config.jev_model, timeout_s=config.jev_timeout_s,
        card_provider=card_provider, observer=observer,
    )


async def _run(config: Config) -> None:
    storage = Storage.connect(config.db_path)
    bot = _make_bot(config)
    gateway = AiogramGateway(bot, config.admin_chat_id)

    async with httpx.AsyncClient(proxy=config.https_proxy, timeout=30.0) as http:
        pipeline = Pipeline(
            storage=storage,
            gateway=gateway,
            config=config,
            banlist_check=_make_banlist_check(http),
            llm_classify=_make_llm_classify(http, config),
            jev_shadow=_make_jev_shadow(http, config),
        )
        admin = Admin(storage, gateway, config)
        reporter = ReportHandler(storage=storage, gateway=gateway)
        dp = build_dispatcher(
            bot=bot,
            storage=storage,
            gateway=gateway,
            config=config,
            pipeline=pipeline,
            admin=admin,
            reporter=reporter,
        )
        # B-006: добить незавершённые баны, если прошлый процесс упал в середине.
        await pipeline.reconcile_pending_bans()
        # B-004+B-006b: периодический runtime-reconcile рядом с long-polling -
        # добивает баны, зависшие уже во время работы (flood/краш), без рестарта.
        reconcile_task = asyncio.create_task(pipeline.run_periodic_reconcile())
        quarantine_task = asyncio.create_task(pipeline.run_quarantine_sweeper())
        log.info("Спамогон запущен, long-polling начат")
        try:
            await dp.start_polling(bot)
        finally:
            for task in (reconcile_task, quarantine_task):
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            await bot.session.close()
            storage.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        config = load_config()
    except ConfigError as e:
        raise SystemExit(f"Ошибка конфигурации: {e}")
    asyncio.run(_run(config))


if __name__ == "__main__":
    main()

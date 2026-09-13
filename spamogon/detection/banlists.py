"""Параллельная проверка CAS и lols с независимым fail-open (FR-026)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from .ladder import BanlistHit
from .lols import LolsInfo

CasCheck = Callable[[int], Awaitable[bool]]
LolsCheck = Callable[[int], Awaitable[LolsInfo | None]]
log = logging.getLogger(__name__)


async def check_banlists(user_id: int, *, cas: CasCheck, lols: LolsCheck) -> BanlistHit | None:
    """Оба списка одним заходом, запросы параллельно (US-022)."""
    cas_result, lols_result = await asyncio.gather(
        cas(user_id), lols(user_id), return_exceptions=True
    )
    for source, result in (("cas", cas_result), ("lols", lols_result)):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, Exception):
            log.warning("%s недоступен: %s", source, result)
    # FR-026: при двойном попадании оставляем привычный источник в отчетах.
    if cas_result is True:
        return BanlistHit(source="cas")
    if isinstance(lols_result, LolsInfo) and (
        lols_result.banned or lols_result.offenses is not None or lols_result.spam_factor is not None
    ):
        return BanlistHit(source="lols", banned=lols_result.banned,
                          offenses=lols_result.offenses, spam_factor=lols_result.spam_factor)
    return None

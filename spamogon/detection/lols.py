"""Второй список спамеров и репутация аккаунта (FR-026, FR-027)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import httpx

LOLS_BASE_URL = "https://api.lols.bot"
log = logging.getLogger("spamogon.lols")


@dataclass(frozen=True)
class LolsInfo:
    banned: bool
    offenses: int | None = None
    spam_factor: float | None = None


async def lols_check(
    user_id: int, client: httpx.AsyncClient, base_url: str = LOLS_BASE_URL
) -> LolsInfo | None:
    """Неоднозначный ответ не дает права банить (FR-026, fail-open)."""
    try:
        resp = await client.get(f"{base_url.rstrip('/')}/account", params={"id": user_id})
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("lols недоступен: %s", exc)
        return None
    # FR-026: truthy-строка или ответ о другом аккаунте могут забанить живого
    # человека. Доверяем только успешному ответу с точным id и булевым banned.
    if (not isinstance(data, dict) or data.get("ok") is not True
            or type(data.get("user_id")) is not int or data["user_id"] != user_id
            or type(data.get("banned")) is not bool):
        log.warning("lols: некорректный ответ для user=%s", user_id)
        return None
    offenses = data.get("offenses")
    factor = data.get("spam_factor")
    # FR-027: текст сервиса не должен стать инструкцией в сигналах LLM.
    if offenses is not None and (type(offenses) is not int or offenses < 0):
        log.warning("lols: некорректный offenses для user=%s", user_id)
        offenses = None
    if factor is not None and (
        type(factor) not in (int, float) or not math.isfinite(factor) or factor < 0
    ):
        log.warning("lols: некорректный spam_factor для user=%s", user_id)
        factor = None
    return LolsInfo(banned=data["banned"], offenses=offenses, spam_factor=factor)

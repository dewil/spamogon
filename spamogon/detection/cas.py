"""CAS-проверка (Combot Anti-Spam): известный спамер -> бан без LLM (FR-002 п.3).

Fail-open: ошибка сети/сервиса CAS не должна приводить к бану, поэтому при любом
сбое возвращаем False (не в базе).
"""

from __future__ import annotations

import httpx

CAS_BASE_URL = "https://api.cas.chat"


async def cas_check(user_id: int, client: httpx.AsyncClient, base_url: str = CAS_BASE_URL) -> bool:
    """True, если user_id числится в базе CAS (известный спамер)."""
    try:
        resp = await client.get(f"{base_url}/check", params={"user_id": user_id})
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return False
    # C-008: строгая проверка типа и значения. `[]` не роняет AttributeError, а
    # `{"ok": "false"}`/`{"ok": 1}` не даёт ложного бана - банит только явный
    # булев true (CAS отвечает ok: true/false).
    return isinstance(data, dict) and data.get("ok") is True

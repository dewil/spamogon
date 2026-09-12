"""Разбор ответа lols.bot и fail-open при его недоступности (FR-026, FR-027)."""

import httpx

from spamogon.detection.lols import LOLS_BASE_URL, LolsInfo, lols_check


def client_returning(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_lols_banned_user_with_reputation():
    """FR-026/027: активный спамер - banned=True, offenses и spam_factor разобраны."""

    def handler(request):
        return httpx.Response(
            200,
            json={
                "ok": True,
                "user_id": 8704077033,
                "banned": True,
                "when": "2026-08-22 03:25:35 UTC",
                "offenses": 8,
                "spam_factor": 44.44,
            },
        )

    async with client_returning(handler) as c:
        info = await lols_check(8704077033, c)
    assert info == LolsInfo(banned=True, offenses=8, spam_factor=44.44)


async def test_lols_clean_user_without_reputation_fields():
    """FR-027: у неактивного аккаунта offenses/spam_factor в ответе нет вовсе -
    не должны выдумываться нулями или домысливаться."""

    def handler(request):
        return httpx.Response(200, json={"ok": True, "user_id": 1, "banned": False, "when": None})

    async with client_returning(handler) as c:
        info = await lols_check(1, c)
    assert info == LolsInfo(banned=False, offenses=None, spam_factor=None)


async def test_lols_request_url_contains_user_id():
    """FR-026: запрос идет по id=<user_id>, как задано в спецификации."""
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"ok": True, "user_id": 42, "banned": False, "when": None})

    async with client_returning(handler) as c:
        await lols_check(42, c)
    assert "id=42" in seen["url"]


async def test_lols_default_base_url_is_official_host():
    """FR-026: без явного base_url используется официальный хост api.lols.bot."""
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"ok": True, "user_id": 1, "banned": False, "when": None})

    async with client_returning(handler) as c:
        await lols_check(1, c)
    assert seen["url"].startswith(LOLS_BASE_URL)


async def test_lols_custom_base_url_is_respected():
    """base_url переопределяем (например для теста через MockTransport с зеркалом)."""
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"ok": True, "user_id": 1, "banned": False, "when": None})

    async with client_returning(handler) as c:
        await lols_check(1, c, base_url="https://mirror.example")
    assert seen["url"].startswith("https://mirror.example")


async def test_lols_timeout_fails_open_none():
    """FR-005/026: недоступность сервиса не банит и не роняет обработку - None."""

    def handler(request):
        raise httpx.TimeoutException("timed out")

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None


async def test_lols_connect_error_fails_open_none():
    """FR-005/026: сетевой сбой (нет соединения) - fail-open, None."""

    def handler(request):
        raise httpx.ConnectError("no route")

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None


async def test_lols_5xx_fails_open_none():
    """FR-005/026: сервис лежит (5xx) - fail-open, None."""

    def handler(request):
        return httpx.Response(503, text="service unavailable")

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None


async def test_lols_non_json_body_fails_open_none():
    """Ответ не в JSON (например HTML-заглушка) - не разобрать, fail-open, None."""

    def handler(request):
        return httpx.Response(200, text="<html>not json</html>")

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None


async def test_lols_missing_banned_field_fails_open_none():
    """Ответ без ключевого поля 'banned' неразбираем - не считаем чистым молча."""

    def handler(request):
        return httpx.Response(200, json={"ok": True, "user_id": 1})

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None


async def test_lols_non_object_json_fails_open_none():
    """C8-класс: JSON есть, но это не объект - не должно падать с AttributeError."""

    def handler(request):
        return httpx.Response(200, json=[1, 2, 3])

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None


async def test_lols_banned_field_wrong_type_fails_open_none():
    """C8-класс: banned не булево значение - не доверяем truthy-приведению строки."""

    def handler(request):
        return httpx.Response(200, json={"ok": True, "banned": "true"})

    async with client_returning(handler) as c:
        assert await lols_check(1, c) is None

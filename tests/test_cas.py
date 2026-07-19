import httpx

from spamogon.detection.cas import cas_check


def client_returning(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_cas_listed_user_returns_true():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"ok": True, "result": {"offenses": 3}})

    async with client_returning(handler) as c:
        assert await cas_check(777, c) is True
    assert "user_id=777" in seen["url"]


async def test_cas_clean_user_returns_false():
    def handler(request):
        return httpx.Response(200, json={"ok": False, "description": "Record not found."})

    async with client_returning(handler) as c:
        assert await cas_check(1, c) is False


async def test_cas_http_error_fails_open_false():
    def handler(request):
        return httpx.Response(500, text="boom")

    async with client_returning(handler) as c:
        assert await cas_check(1, c) is False


async def test_cas_network_error_fails_open_false():
    def handler(request):
        raise httpx.ConnectError("no network")

    async with client_returning(handler) as c:
        assert await cas_check(1, c) is False


async def test_cas_non_object_json_is_false_not_crash():
    # C8: [] вместо объекта раньше -> AttributeError; теперь спокойный False.
    def handler(request):
        return httpx.Response(200, json=[])

    async with client_returning(handler) as c:
        assert await cas_check(1, c) is False


async def test_cas_string_ok_is_not_truthy_ban():
    # C8: {"ok": "false"} - строка truthy давала ложный бан; нужен строгий True.
    def handler(request):
        return httpx.Response(200, json={"ok": "false"})

    async with client_returning(handler) as c:
        assert await cas_check(1, c) is False


async def test_cas_ok_must_be_boolean_true():
    # C8: только настоящий булев true = "в базе CAS".
    def handler(request):
        return httpx.Response(200, json={"ok": 1})

    async with client_returning(handler) as c:
        assert await cas_check(1, c) is False

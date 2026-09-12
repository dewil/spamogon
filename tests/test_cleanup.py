"""Per-chat флаг уборки сервисных сообщений о входе/выходе (FR-029, US-025).

Предположение теста (контракт дает только Chat.cleanup и Storage.set_cleanup,
а не способ завести чат): чат заводится storage.add_chat(chat_id, topic_id) и
читается storage.get_chat(chat_id) - имена по аналогии с регистрацией чата из
FR-006, в данном контракте не зафиксированы явно.
"""

from spamogon.admin import Admin
from spamogon.storage import Storage

from tests.fakes import FakeGateway

CHAT_ID = -100
TOPIC_ID = 1


def make_chat(storage):
    storage.add_chat(CHAT_ID, TOPIC_ID, "Test chat")


async def test_cleanup_off_by_default(storage):
    """FR-029: у только что подключенного чата уборка выключена по умолчанию."""
    make_chat(storage)
    assert storage.get_chat(CHAT_ID).cleanup is False


async def test_set_cleanup_on_persists(storage):
    """FR-029: Storage.set_cleanup(chat_id, True) включает и сохраняет флаг."""
    make_chat(storage)
    storage.set_cleanup(CHAT_ID, True)
    assert storage.get_chat(CHAT_ID).cleanup is True


async def test_set_cleanup_off_persists(storage):
    """FR-029: флаг можно вернуть обратно в выключенное состояние."""
    make_chat(storage)
    storage.set_cleanup(CHAT_ID, True)
    storage.set_cleanup(CHAT_ID, False)
    assert storage.get_chat(CHAT_ID).cleanup is False


async def test_admin_cleanup_on_command_enables_flag(storage):
    """US-025: команда /cleanup on в топике чата включает флаг для этого чата."""
    make_chat(storage)
    admin = Admin(gateway=FakeGateway(), storage=storage, config=None)

    await admin.cleanup(CHAT_ID, TOPIC_ID, "on")

    assert storage.get_chat(CHAT_ID).cleanup is True


async def test_admin_cleanup_off_command_disables_flag(storage):
    """US-025: команда /cleanup off выключает флаг обратно."""
    make_chat(storage)
    storage.set_cleanup(CHAT_ID, True)
    admin = Admin(gateway=FakeGateway(), storage=storage, config=None)

    await admin.cleanup(CHAT_ID, TOPIC_ID, "off")

    assert storage.get_chat(CHAT_ID).cleanup is False


async def test_cleanup_flag_survives_restart(storage_path):
    """FR-029: флаг хранится в SQLite и переживает перезапуск процесса,
    а не сбрасывается в память при рестарте."""
    st = Storage.connect(storage_path)
    st.add_chat(CHAT_ID, TOPIC_ID, "Test chat")
    st.set_cleanup(CHAT_ID, True)
    st.close()

    st2 = Storage.connect(storage_path)
    try:
        assert st2.get_chat(CHAT_ID).cleanup is True
    finally:
        st2.close()


# US-025 требует также, чтобы включенная уборка не мешала капче, алерту о входе
# бота и проверке по бан-листам (FR-028). Это поведение обработчика
# new_chat_members / left_chat_member, которого в данном контракте нет -
# per-chat флаг здесь проверен только на уровне Storage/Admin. См. вопросы к спеке.

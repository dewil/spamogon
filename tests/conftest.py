import pytest

from spamogon.storage import Storage


@pytest.fixture
def storage():
    st = Storage.connect(":memory:")
    yield st
    st.close()


@pytest.fixture
def storage_path(tmp_path):
    """Путь к файловой БД - для проверок, что состояние переживает рестарт."""
    return str(tmp_path / "spamogon.db")

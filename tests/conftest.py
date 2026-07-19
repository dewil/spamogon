import pytest

from spamogon.storage import Storage


@pytest.fixture
def storage():
    st = Storage.connect(":memory:")
    yield st
    st.close()

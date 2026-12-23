import os
from collections.abc import Iterator

import pytest

from tests.desktop.fake_api import FakeApi

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def api() -> Iterator[FakeApi]:
    with FakeApi() as server:
        yield server

from collections.abc import Iterator

import pytest

from services.api.smoke import SmokeFailure, check_api
from tests.api.support import EXTRACTOR, FakeRecognizer, make_app, serve


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    with serve(make_app()) as address:
        yield f"http://{address}"


def test_running_api_passes(url: str) -> None:
    assert "fake-1 (app_demo)" in check_api(url, "fake-1", "app_demo", EXTRACTOR)


@pytest.mark.parametrize(
    "expected",
    [
        ("fake-2", "app_demo", EXTRACTOR),
        ("fake-1", "evaluation", EXTRACTOR),
        ("fake-1", "app_demo", "khac"),
    ],
)
def test_wrong_version_role_or_extractor_fails(url: str, expected: tuple[str, str, str]) -> None:
    with pytest.raises(SmokeFailure, match="API chạy"):
        check_api(url, *expected)


def test_broken_inference_fails() -> None:
    recognizer = FakeRecognizer()
    with serve(make_app(recognizer)) as address:
        recognizer.error = RuntimeError("hỏng")
        with pytest.raises(SmokeFailure, match="/v1/recognize trả 500"):
            check_api(f"http://{address}", "fake-1", "app_demo", EXTRACTOR)

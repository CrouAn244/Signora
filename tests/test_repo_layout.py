import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "repo_layout.json"
REQUIRED_PATHS: list[str] = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("relative_path", REQUIRED_PATHS)
def test_required_path_exists(relative_path: str) -> None:
    assert (ROOT / relative_path).exists(), f"Missing required path: {relative_path}"

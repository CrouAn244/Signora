import importlib
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_package_version_matches_project() -> None:
    import signora

    with (ROOT / "pyproject.toml").open("rb") as project_file:
        project = tomllib.load(project_file)
    assert signora.__version__ == project["project"]["version"]


@pytest.mark.parametrize(
    "module",
    [
        "signora.keypoints",
        "signora.contracts",
        "signora.features",
        "signora.segmentation",
        "signora.retrieval",
        "signora.bundle",
    ],
)
def test_subpackage_is_importable(module: str) -> None:
    importlib.import_module(module)

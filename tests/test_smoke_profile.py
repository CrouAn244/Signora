import runpy
import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import cast

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_profile.py"


def load_main() -> Callable[[list[str]], int]:
    assert SCRIPT.is_file(), "Missing smoke profile CLI"
    return cast("Callable[[list[str]], int]", runpy.run_path(str(SCRIPT))["main"])


@pytest.mark.parametrize("args", [[], ["--profile", "unknown"], ["--unknown"]])
def test_invalid_arguments_exit_nonzero(args: list[str]) -> None:
    main = load_main()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("profile", ["win-app", "win-ml", "linux-api"])
def test_wrong_platform_fails_before_runtime_imports(
    profile: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    main = load_main()
    monkeypatch.setattr(sys, "platform", "unsupported")
    for module in ("torch", "PySide6", "mediapipe", "cv2", "sklearn", "fastapi", "uvicorn"):
        monkeypatch.setitem(sys.modules, module, None)
    assert main(["--profile", profile]) == 1
    assert "FAIL platform:" in capsys.readouterr().out


@pytest.fixture
def installed_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[list[str]], None]:
    def install(names: list[str]) -> None:
        distributions: list[metadata.Distribution] = []
        for index, name in enumerate(names):
            info = tmp_path / f"synthetic_{index}-0.0.0.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.0.0\n", encoding="utf-8"
            )
            distributions.append(metadata.PathDistribution(info))
        monkeypatch.setattr(metadata, "distributions", lambda: distributions)

    return install


@pytest.mark.parametrize(
    "name", ["torch", "PySide6", "mediapipe", "opencv_python", "opencv-contrib-python"]
)
def test_dev_rejects_runtime_metadata(
    name: str,
    installed_metadata: Callable[[list[str]], None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    installed_metadata([name])
    main = load_main()
    code: int | str | None
    try:
        code = main(["--profile", "dev"])
    except SystemExit as error:
        code = error.code
    assert code == 1
    assert "FAIL absent distributions:" in capsys.readouterr().out


@pytest.mark.parametrize("os_name", ["win32", "linux"])
def test_clean_dev_passes_without_runtime_imports(
    os_name: str,
    installed_metadata: Callable[[list[str]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    installed_metadata(["numpy", "pydantic", "pytest", "ruff", "mypy"])
    monkeypatch.setattr(sys, "platform", os_name)
    for module in ("torch", "PySide6", "mediapipe", "cv2", "sklearn", "fastapi", "uvicorn"):
        monkeypatch.setitem(sys.modules, module, None)
    main = load_main()
    code: int | str | None
    try:
        code = main(["--profile", "dev"])
    except SystemExit as error:
        code = error.code
    assert code == 0
    assert "PASS profile: dev" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["PyQt5", "PyQt6", "PyQt6-Qt6", "PySide2", "qtpy", "qt5"])
def test_linux_api_rejects_qt_metadata(
    name: str, installed_metadata: Callable[[list[str]], None]
) -> None:
    installed_metadata([name])
    check_absent = cast("Callable[..., None]", runpy.run_path(str(SCRIPT))["check_absent"])
    with pytest.raises(RuntimeError, match="absent distributions"):
        check_absent(linux_api=True)

# PyInstaller onedir cho app desktop. Chạy qua scripts/build_exe.ps1 (đặt hai biến môi trường dưới).
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parents[2]  # noqa: F821
HERE = Path(SPECPATH)  # noqa: F821

# matplotlib chỉ dùng để vẽ landmark 3D trong mediapipe: hook lúc chạy thay bằng module rỗng.
EXCLUDES = [
    *("torch", "sklearn", "scipy", "transformers", "mlflow", "fastapi", "uvicorn", "jax"),
    *("matplotlib", "PIL", "pandas", "IPython", "tkinter", "sounddevice", "pytest"),
    # Gói chỉ dùng khi phát triển, bị kéo theo qua import tuỳ chọn nếu môi trường build có sẵn.
    *("mypy", "ast_serialize", "librt", "werkzeug", "markupsafe", "click", "rich", "pygments"),
    *("yaml", "cryptography", "setuptools", "win32api", "pywintypes", "win32con"),
    *("PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtWebEngineCore", "PySide6.QtPdf"),
]

analysis = Analysis(  # noqa: F821
    [str(ROOT / "apps" / "desktop" / "__main__.py")],
    pathex=[str(ROOT), str(ROOT / "src")],
    binaries=collect_dynamic_libs("mediapipe"),
    datas=[
        (os.environ["SIGNORA_BUILD_MODEL"], "assets"),
        (os.environ["SIGNORA_BUILD_INFO"], "assets"),
    ],
    hiddenimports=collect_submodules("signora.keypoints"),
    runtime_hooks=[str(HERE / "stub_matplotlib.py")],
    excludes=EXCLUDES,
)
exe = EXE(  # noqa: F821
    PYZ(analysis.pure),  # noqa: F821
    analysis.scripts,
    exclude_binaries=True,
    name="Signora",
    console=False,
    upx=False,
)
COLLECT(exe, analysis.binaries, analysis.datas, name="Signora", upx=False)  # noqa: F821

"""Check one installed runtime profile using only small synthetic operations."""

import argparse
import os
import platform
import sys
from importlib import metadata


def check(name: str, valid: bool, detail: str) -> None:
    if not valid:
        raise RuntimeError(f"{name}: {detail}")
    print(f"PASS {name}: {detail}")


def check_version(distribution: str, expected: str | None = None) -> None:
    actual = metadata.version(distribution)
    check(distribution, expected is None or actual == expected, f"{actual} (expected {expected})")


def check_absent(*, linux_api: bool, dev: bool = False) -> None:
    installed = {
        dist.metadata["Name"].lower().replace("_", "-") for dist in metadata.distributions()
    }
    if dev:
        forbidden = {
            name
            for name in installed
            if name in {"torch", "mediapipe"} or name.startswith(("pyside", "opencv-"))
        }
    elif linux_api:
        forbidden = {
            name
            for name in installed
            if name.startswith(
                ("pyside", "pyqt", "qt", "shiboken", "opencv-", "nvidia-", "mlflow", "dvc")
            )
            or name in {"mediapipe", "ruff", "mypy", "pytest"}
        }
    else:
        forbidden = installed & {"torch"}
    check("absent distributions", not forbidden, f"unexpected: {sorted(forbidden)}")


def smoke_app() -> None:
    import cv2
    import numpy as np
    from mediapipe.tasks.python.vision import HolisticLandmarker
    from PySide6 import QtCore, QtMultimedia

    check_version("pyside6", "6.12.1")
    check_version("mediapipe", "1.2.3")
    check_version("opencv-contrib-python", "5.1.0.95")
    check("QtCore", QtCore.qVersion() == "6.12.1", QtCore.qVersion())
    check("QtMultimedia", QtMultimedia.QMediaPlayer is not None, "QMediaPlayer import")
    check("MediaPipe Tasks", HolisticLandmarker is not None, "HolisticLandmarker import")
    installed = {
        dist.metadata["Name"].lower().replace("_", "-") for dist in metadata.distributions()
    }
    providers = {
        name.lower().replace("_", "-") for name in metadata.packages_distributions().get("cv2", [])
    } | {name for name in installed if name.startswith("opencv-")}
    check("cv2 provider", providers == {"opencv-contrib-python"}, str(sorted(providers)))
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    check("OpenCV synthetic BGR to RGB", bool(np.array_equal(rgb, [[[30, 20, 10]]])), "RGB")


def smoke_tensor(*, cuda: bool) -> None:
    import sklearn
    import torch

    check_version("scikit-learn", "1.9.1")
    check("scikit-learn import", sklearn.__version__ == "1.9.1", sklearn.__version__)
    expected = "2.11.0+cu128" if cuda else "2.11.0+cpu"
    check_version("torch", expected)
    check("torch runtime", torch.__version__ == expected, str(torch.__version__))
    expected_cuda = "12.8" if cuda else None
    check("CUDA build", torch.version.cuda == expected_cuda, str(torch.version.cuda))
    if cuda:
        check("CUDA available", torch.cuda.is_available(), "required GPU")
    device = "cuda" if cuda else "cpu"
    left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    right = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)
    result = left @ right
    if cuda:
        torch.cuda.synchronize()
    expected_result = torch.tensor([[19.0, 22.0], [43.0, 50.0]], device=device)
    check("synthetic matmul", torch.equal(result, expected_result), f"device={result.device}")


def smoke_api() -> None:
    import fastapi
    import uvicorn

    check_version("fastapi", "0.165.0")
    check_version("uvicorn")
    check("FastAPI import", fastapi.FastAPI is not None, fastapi.__version__)
    check("Uvicorn import", uvicorn.Config is not None, uvicorn.__version__)
    smoke_tensor(cuda=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", required=True, choices=("dev", "win-app", "win-ml", "linux-api")
    )
    args = parser.parse_args(argv)
    try:
        supported_platforms = (
            {"win32", "linux"}
            if args.profile == "dev"
            else {"linux"}
            if args.profile == "linux-api"
            else {"win32"}
        )
        check(
            "platform",
            sys.platform in supported_platforms,
            f"{sys.platform}, need {sorted(supported_platforms)}",
        )
        check("architecture", platform.machine().lower() in {"amd64", "x86_64"}, platform.machine())
        check("Python", platform.python_version() == "3.12.16", platform.python_version())
        # Run this before importing native libraries, whose initializers can crash.
        if args.profile == "win-app":
            check("ASCII cwd", os.getcwd().isascii(), "MediaPipe requires ASCII cwd")

        import signora

        check("signora", signora.__version__ == "0.1.0", signora.__version__)
        check_version("numpy", "2.5.5")
        check_version("pydantic", "2.14.4")
        if args.profile in {"dev", "win-app", "linux-api"}:
            check_absent(linux_api=args.profile == "linux-api", dev=args.profile == "dev")
        if args.profile == "win-app":
            smoke_app()
        elif args.profile == "win-ml":
            smoke_tensor(cuda=True)
        elif args.profile == "linux-api":
            smoke_api()
    except Exception as error:
        print(f"FAIL {error}")
        return 1
    print(f"PASS profile: {args.profile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Hook lúc chạy: mediapipe nạp matplotlib chỉ cho hàm vẽ 3D mà app không gọi (đỡ khoảng 30 MB)."""

import sys
from types import ModuleType

_root = ModuleType("matplotlib")
_root.pyplot = ModuleType("matplotlib.pyplot")  # type: ignore[attr-defined]
sys.modules["matplotlib"] = _root
sys.modules["matplotlib.pyplot"] = _root.pyplot

"""RAM đỉnh của tiến trình trong một khối lệnh. Chỉ dùng thư viện chuẩn."""

import ctypes
import sys
import threading
from pathlib import Path
from typing import Self

SAMPLE_S = 0.2


class _Counters(ctypes.Structure):
    _fields_ = (
        ("size", ctypes.c_ulong),
        ("page_faults", ctypes.c_ulong),
        ("peak_working_set", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        *((f"other_{i}", ctypes.c_size_t) for i in range(6)),
    )


def resident_mb() -> float | None:
    """RAM vật lý tiến trình đang giữ; None khi hệ điều hành không cho biết."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        read = kernel.K32GetProcessMemoryInfo
        read.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
        counters = _Counters(size=ctypes.sizeof(_Counters))
        if not read(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            return None
        return float(counters.working_set) / 2**20
    try:
        status = Path("/proc/self/status").read_text(encoding="ascii")
    except OSError:
        return None
    return next(
        (int(line.split()[1]) / 1024 for line in status.splitlines() if line.startswith("VmRSS")),
        None,
    )


class PeakRam:
    """Lấy mẫu mỗi SAMPLE_S giây. Số đỉnh hệ điều hành giữ tính từ lúc mở tiến trình nên không
    tách được từng run khi nhiều run chạy nối nhau."""

    def __init__(self) -> None:
        self.mb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _sample(self) -> None:
        now = resident_mb()
        if now is not None:
            self.mb = max(self.mb or 0.0, now)

    def _watch(self) -> None:
        while not self._stop.wait(SAMPLE_S):
            self._sample()

    def __enter__(self) -> Self:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

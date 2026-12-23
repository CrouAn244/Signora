"""Trạng thái dùng chung của app: mạng, bộ trích keypoint, phiên bản API đang ghim."""

from collections.abc import Coroutine
from concurrent.futures import CancelledError, Future
from contextlib import suppress
from enum import StrEnum
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from apps.desktop.backend import KeypointBackend
from apps.desktop.config import Settings
from apps.desktop.net import ApiClient, ClientError, Network, check_compatible
from signora.contracts.codec import SCHEMA_VERSION
from signora.contracts.results import CLIENT_VERSION, ErrorCode, VersionInfo
from signora.contracts.stream import Hello

RETRY_MS = 5000


class NetTask(QObject):
    """Kết quả một coroutine đưa về luồng UI. Sau cancel() không còn tín hiệu nào."""

    done = Signal(object)
    failed = Signal(object)
    _settled = Signal(object)

    def __init__(self, network: Network, work: Coroutine[Any, Any, Any], parent: QObject) -> None:
        super().__init__(parent)
        self._cancelled = False
        self._settled.connect(self._deliver)
        self._future: Future[Any] = network.submit(work)
        # Chạy trên luồng mạng; object Qt có thể đã bị xoá khi thoát app.
        self._future.add_done_callback(self._notify)

    def _notify(self, future: Future[Any]) -> None:
        with suppress(RuntimeError):
            self._settled.emit(future)

    def cancel(self) -> None:
        self._cancelled = True
        self._future.cancel()
        self.deleteLater()

    def _deliver(self, future: Future[Any]) -> None:
        if self._cancelled:
            return
        self.deleteLater()
        try:
            value = future.result()
        except CancelledError:
            return
        except ClientError as error:
            self.failed.emit(error)
        except Exception as error:
            self.failed.emit(ClientError("App gặp lỗi khi gọi API.", detail=repr(error)))
        else:
            self.done.emit(value)


class ApiState(StrEnum):
    CHECKING = "checking"
    READY = "ready"
    OFFLINE = "offline"  # tự thử lại
    NO_MODEL = "no_model"  # API chạy nhưng chưa có bundle: vẫn tra cứu được, tự thử lại
    INCOMPATIBLE = "incompatible"  # người dùng phải cập nhật


class AppContext(QObject):
    api_changed = Signal()

    def __init__(
        self, settings: Settings, backend: KeypointBackend, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.backend = backend
        self.network = Network()
        self.client = ApiClient(settings)
        self.version: VersionInfo | None = None
        self.state = ApiState.CHECKING
        self.problem = ""
        self._task: NetTask | None = None
        self._retry = QTimer(self, interval=RETRY_MS, singleShot=True)
        self._retry.timeout.connect(self.check_api)

    @property
    def ready(self) -> bool:
        return self.state is ApiState.READY

    @property
    def lookup_ready(self) -> bool:
        """Tra cứu không dùng mô hình hay extractor, chỉ cần API nhận phiên bản client này."""
        if self.state is ApiState.INCOMPATIBLE and self.version is not None:
            return CLIENT_VERSION in self.version.supported_client_versions
        return self.state in (ApiState.READY, ApiState.NO_MODEL)

    def run(self, work: Coroutine[Any, Any, Any]) -> NetTask:
        return NetTask(self.network, work, self)

    def check_api(self, *, quiet: bool = False) -> None:
        """quiet: kiểm ngầm, giữ trạng thái cũ tới khi có kết quả. Tự thử lại luôn là kiểm ngầm."""
        self._retry.stop()
        if self._task:
            self._task.cancel()
        if not quiet and self.state not in (ApiState.OFFLINE, ApiState.NO_MODEL):
            self._set(ApiState.CHECKING)
        self._task = self.run(self.client.version())
        self._task.done.connect(self._on_version)
        self._task.failed.connect(self._on_failed)

    def report(self, error: ClientError) -> None:
        """Lỗi gặp khi đang dùng: mất kết nối hoặc lệch phiên bản thì kiểm lại API ngay."""
        if error.code is ErrorCode.INCOMPATIBLE:
            self.check_api()
        elif error.code in (None, ErrorCode.NOT_READY):
            self.check_api(quiet=True)

    def hello(self) -> Hello:
        assert self.version is not None
        return Hello(
            client_version=CLIENT_VERSION,
            schema_version=SCHEMA_VERSION,
            extractor_version=self.backend.extractor_version,
            expected_bundle_version=self.version.bundle_version,
        )

    def close(self) -> None:
        self._retry.stop()
        if self._task:  # để lỗi do đóng kết nối không bị hiểu là API mất và hẹn thử lại
            self._task.cancel()
            self._task = None
        with suppress(Exception):
            self.network.submit(self.client.aclose()).result(2)
        self.network.close()

    def _on_version(self, version: VersionInfo) -> None:
        self._task = None
        self.version = version
        reasons = check_compatible(version, SCHEMA_VERSION, self.backend.extractor_version)
        if reasons:
            self._set(
                ApiState.INCOMPATIBLE,
                "App và API không cùng phiên bản nên đã khoá nhận diện: " + "; ".join(reasons),
            )
        else:
            self._set(ApiState.READY)

    def _on_failed(self, error: ClientError) -> None:
        self._task = None
        self.version = None
        waiting = error.code is ErrorCode.NOT_READY
        state = ApiState.NO_MODEL if waiting else ApiState.OFFLINE
        self._set(state, error.message + " Đang tự thử lại.")
        self._retry.start()

    def _set(self, state: ApiState, problem: str = "") -> None:
        self.state, self.problem = state, problem
        self.api_changed.emit()

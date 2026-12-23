"""Frame đã trích keypoint và một lượt ghi: timestamp thật, frame bị bỏ để lại khoảng trống seq."""

from dataclasses import dataclass, field

from signora.contracts.codec import BoolArray, FloatArray, encode_mask, encode_points
from signora.contracts.sequence import MAX_REST_FRAMES, Frame, KeypointSequence


@dataclass(frozen=True, slots=True)
class TrackedFrame:
    seq: int  # đếm mọi frame camera trả về, kể cả frame bị bỏ vì quá tải
    t_ms: int  # lúc camera trả frame, tính từ khi mở camera
    points: FloatArray
    mask: BoolArray
    width: int
    height: int


@dataclass(slots=True)
class TurnClock:
    """Đổi seq và t_ms của camera về gốc 0 của lượt, giữ nguyên khoảng cách giữa các frame."""

    _origin: tuple[int, int] | None = None
    last_t_ms: int = 0

    def convert(self, tracked: TrackedFrame) -> Frame:
        if self._origin is None:
            self._origin = (tracked.seq, tracked.t_ms)
        self.last_t_ms = tracked.t_ms - self._origin[1]
        return Frame(
            seq=tracked.seq - self._origin[0],
            t_ms=self.last_t_ms,
            points_b64=encode_points(tracked.points),
            mask_b64=encode_mask(tracked.mask),
        )


@dataclass(slots=True)
class TurnRecorder:
    width: int
    height: int
    fps: float
    frames: list[Frame] = field(default_factory=list)
    _clock: TurnClock = field(default_factory=TurnClock)

    def add(self, tracked: TrackedFrame) -> bool:
        """False khi lượt đã đầy: không cắt thầm, bên gọi phải báo người dùng làm lại."""
        if len(self.frames) >= MAX_REST_FRAMES:
            return False
        self.frames.append(self._clock.convert(tracked))
        return True

    @property
    def missing(self) -> int:
        return self.frames[-1].seq + 1 - len(self.frames) if self.frames else 0

    def build(self, extractor_version: str) -> KeypointSequence:
        return KeypointSequence(
            extractor_version=extractor_version,
            fps_nominal=self.fps,
            width=self.width,
            height=self.height,
            frames=self.frames,
        )

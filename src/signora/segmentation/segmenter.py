"""Máy trạng thái khoảng nghỉ: chờ -> hoạt động -> nghỉ ứng viên -> kết thúc.

Xử lý từng frame một nên cách chia chunk không ảnh hưởng kết quả.
"""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from signora.contracts.bundle import SegmentationConfig
from signora.contracts.codec import BoolArray, FloatArray
from signora.contracts.interfaces import Segment
from signora.contracts.sequence import KeypointArrays
from signora.segmentation.motion import MotionMeter

# Khi chờ chỉ giữ chừng này ms trước, đủ để lùi về lúc tay bắt đầu nhích.
PREROLL_MS = 300
# Đoạn ngắn đi từ tay giơ yên tới tay hạ: là động tác thu tay, không phải ký hiệu.
RETRACT_MS = 700


class _State(Enum):
    IDLE = auto()
    ACTIVE = auto()
    PAUSE = auto()  # nghỉ ứng viên


@dataclass(frozen=True, slots=True)
class _Frame:
    t_ms: int
    points: FloatArray
    mask: BoolArray
    lowered: bool


class PauseSegmenter:
    """Bản cài của contracts.interfaces.Segmenter. Dùng cho một phiên, không an toàn đa luồng."""

    def __init__(self, config: SegmentationConfig, width: int, height: int) -> None:
        self._config = config
        self._width, self._height = width, height
        self._next_id = 0
        self._last_ms: int | None = None
        self._clear()

    def _clear(self) -> None:
        self._meter = MotionMeter(self._width, self._height, self._config.max_gap_ms)
        self._state = _State.IDLE
        self._frames: list[_Frame] = []
        self._quiet_ms: int | None = None  # lúc bắt đầu yên của lần nghỉ hiện tại
        self._unsure_ms: int | None = None  # frame đầu của quãng chưa kết luận được
        self._from_rest = False  # đoạn hiện tại bắt đầu từ trạng thái yên, không phải bị cắt giữa

    def reset(self) -> None:
        self._clear()

    def push(self, chunk: KeypointArrays) -> list[Segment]:
        if (chunk.width, chunk.height) != (self._width, self._height):
            raise ValueError("kích thước ảnh của chunk khác phiên")
        if len(chunk) and self._last_ms is not None and chunk.t_ms[0] <= self._last_ms:
            raise ValueError("t_ms phải tăng nghiêm ngặt giữa các chunk")
        done: list[Segment] = []
        for i in range(len(chunk)):
            done += self._step(chunk.points[i], chunk.mask[i], int(chunk.t_ms[i]))
        return done

    def flush(self) -> list[Segment]:
        """Chốt đoạn dở. Phiên có thể tiếp tục, bắt đầu từ trạng thái chờ."""
        done = [] if self._last_ms is None else self._close(self._last_ms)
        self._clear()
        return done

    def _step(self, points: FloatArray, mask: BoolArray, t_ms: int) -> list[Segment]:
        done: list[Segment] = []
        if self._last_ms is not None and t_ms - self._last_ms > self._config.max_gap_ms:
            done = self._close(t_ms)
            self._clear()
        self._last_ms = t_ms

        motion = self._meter.update(points, mask, t_ms)
        frame = _Frame(t_ms, points.copy(), mask.copy(), motion.lowered)
        active = motion.speed >= self._config.start_speed
        quiet = motion.certain and motion.speed < self._config.stop_speed
        rested = self._quiet_ms is not None
        self._mark_quiet(quiet, motion.certain, active, t_ms)

        if self._state is _State.IDLE:
            self._frames.append(frame)
            if active:
                self._state = _State.ACTIVE
                self._from_rest = rested
            else:
                self._trim_idle(quiet)
            return done

        if t_ms - self._frames[0].t_ms > self._config.max_segment_ms:
            if self._state is _State.PAUSE and not active:
                return done + self._end_pause(frame)
            # Vẫn đang chuyển động: phần sau thành đoạn mới, không bỏ.
            done += self._emit(self._frames, t_ms)
            self._state = _State.ACTIVE
            self._from_rest = False
            self._frames = [frame]
            return done

        self._frames.append(frame)
        if active:
            self._state = _State.ACTIVE
        elif quiet:
            self._state = _State.PAUSE
        # Đã vào nghỉ thì chỉ start_speed mới kéo lại; tốc độ lưng chừng vẫn tính là nghỉ.
        if (
            self._state is _State.PAUSE
            and motion.certain
            and self._quiet_ms is not None
            and t_ms - self._quiet_ms >= self._config.min_pause_ms
        ):
            self._frames.pop()
            return done + self._end_pause(frame)
        return done

    def _mark_quiet(self, quiet: bool, certain: bool, active: bool, t_ms: int) -> None:
        if active:
            self._quiet_ms = self._unsure_ms = None
        elif quiet:
            if self._quiet_ms is None:
                # Mất dấu rồi mới thấy yên: tính yên từ lúc mất dấu.
                self._quiet_ms = t_ms if self._unsure_ms is None else self._unsure_ms
            self._unsure_ms = None
        elif certain:
            self._unsure_ms = None
        elif self._unsure_ms is None:
            self._unsure_ms = t_ms

    def _trim_idle(self, quiet: bool) -> None:
        newest = self._frames[-1].t_ms
        if quiet:
            self._frames = self._frames[-1:]
        while newest - self._frames[0].t_ms > PREROLL_MS:
            self._frames.pop(0)

    def _end_pause(self, frame: _Frame) -> list[Segment]:
        done = self._close(frame.t_ms)
        self._state = _State.IDLE
        self._frames = [frame]
        return done

    def _close(self, decided_ms: int) -> list[Segment]:
        """Chốt đoạn đang mở, cắt bỏ phần nghỉ ở cuối."""
        if self._state is _State.IDLE:
            return []
        frames = self._frames
        if self._state is _State.PAUSE and self._quiet_ms is not None:
            frames = [f for f in frames if f.t_ms <= self._quiet_ms]
        return self._emit(frames, decided_ms)

    def _emit(self, frames: list[_Frame], decided_ms: int) -> list[Segment]:
        duration = frames[-1].t_ms - frames[0].t_ms if frames else 0
        if duration < self._config.min_active_ms:
            return []
        retracting = self._from_rest and not frames[0].lowered and frames[-1].lowered
        if retracting and duration <= RETRACT_MS:
            return []
        sequence = KeypointArrays(
            np.stack([f.points for f in frames]),
            np.stack([f.mask for f in frames]),
            np.array([f.t_ms for f in frames], dtype=np.int64),
            self._width,
            self._height,
        )
        segment = Segment(self._next_id, sequence, decided_ms)
        self._next_id += 1
        return [segment]

"""Người tổng hợp, kho clip tổng hợp và cache tương ứng; không có dữ liệu người thật."""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.data.viesign import Clip
from ml.illustrations.refs import RefStore, SourceGate, Workshop, cache_file
from signora.contracts.bundle import Label
from signora.contracts.sequence import KeypointArrays
from signora.keypoints import RAW_SHAPES, RawLandmarks, project, write_cache
from signora.keypoints.video import ExtractedVideo

WIDTH, HEIGHT, FPS = 320, 240, 25
SHOULDER = 60.0  # pixel
CENTRE = np.array([160.0, 70.0])
DOWN = np.array([-0.7, 2.0])

Track = Callable[[float], tuple[float, float]]


def hand_shape(wrist: NDArray[np.float64]) -> NDArray[np.float64]:
    """21 điểm quanh cổ tay, ngón hướng lên; pixel."""
    points = [wrist]
    for finger in range(5):
        base = np.array([(finger - 2) * 4.0, -10.0])
        points += [wrist + base * (1 + 0.35 * joint) for joint in range(4)]
    return np.array(points)


def person(right: Sequence[Any], left: Sequence[Any] | None = None) -> RawLandmarks:
    """Vị trí cổ tay theo bề rộng vai tính từ giữa hai vai; None là mất tay ở frame đó."""
    frames = len(right)
    left = [(0.7, 2.0)] * frames if left is None else left
    size = np.array([WIDTH, HEIGHT])
    raw = {
        name: np.full((frames, *shape), np.nan, np.float32) for name, shape in RAW_SHAPES.items()
    }
    raw["pose"][:] = 0.0
    raw["pose_visibility"][:] = 0.0
    fixed = {0: (0, -0.6), 11: (0.5, 0), 12: (-0.5, 0), 23: (0.35, 1.7), 24: (-0.35, 1.7)}
    fixed |= {2: (0.12, -0.7), 5: (-0.12, -0.7), 9: (0.1, -0.4), 10: (-0.1, -0.4)}
    for t in range(frames):
        body = dict(fixed)
        for wrist, elbow, place, name in (
            (15, 13, left[t], "left_hand"),
            (16, 14, right[t], "right_hand"),
        ):
            if place is not None:
                body[wrist] = place
                body[elbow] = (place[0] * 0.8, 0.9)
                hand = hand_shape(CENTRE + SHOULDER * np.array(place))
                raw[name][t, :, :2] = hand / size
                raw[name][t, :, 2] = 0
        for index, place in body.items():
            raw["pose"][t, index, :2] = (CENTRE + SHOULDER * np.array(place)) / size
            raw["pose_visibility"][t, index] = 1.0
    return raw


def arrays(raw: RawLandmarks, fps: float = FPS) -> KeypointArrays:
    points, mask = project(raw)
    t_ms = np.round(np.arange(len(points)) * 1000 / fps).astype(np.int64)
    return KeypointArrays(points, mask, t_ms, WIDTH, HEIGHT)


def path(*legs: tuple[tuple[float, float], int]) -> list[tuple[float, float]]:
    """Đi đều tới từng đích trong số frame cho trước; đích trùng chỗ đứng là dừng."""
    places = [np.array(legs[0][0], dtype=float)] * legs[0][1]
    for target, count in legs[1:]:
        start = places[-1]
        places += [
            start + (np.array(target) - start) * (0.5 - 0.5 * np.cos(np.pi * (i + 1) / count))
            for i in range(count)
        ]
    return [(float(p[0]), float(p[1])) for p in places]


# Hạ tay, đưa lên A dừng, sang B dừng, xuống C dừng, hạ tay.
A, B, C = (-0.8, 0.1), (0.3, 0.1), (0.3, 0.9)
THREE_HOLDS = path(
    ((-0.7, 2.0), 8),
    (A, 8),
    (A, 8),
    (B, 8),
    (B, 8),
    (C, 8),
    (C, 8),
    ((-0.7, 2.0), 8),
    ((-0.7, 2.0), 6),
)


def write_video(target: Path, frames: int, size: tuple[int, int] = (WIDTH, HEIGHT)) -> None:
    """Mỗi frame mang số thứ tự của nó dưới dạng bảy vạch sáng tối."""
    import cv2

    plain = target.with_name("tmp.mp4")
    writer = cv2.VideoWriter(str(plain), cv2.VideoWriter.fourcc(*"mp4v"), FPS, size)
    assert writer.isOpened()
    bar = size[0] // 7
    for number in range(frames):
        image = np.zeros((size[1], size[0], 3), np.uint8)
        for bit in range(7):
            if number >> bit & 1:
                image[:, bit * bar : (bit + 1) * bar] = 255
        writer.write(image)
    writer.release()
    plain.replace(target)


def frame_number(image: NDArray[Any]) -> int:
    bar = image.shape[1] // 7
    row = image[image.shape[0] // 2]
    return sum(1 << bit for bit in range(7) if row[bit * bar + bar // 2].mean() > 128)


@dataclass
class Library:
    """Kho nhỏ: mỗi clip có video, dòng danh mục và (nếu muốn) cache."""

    base: Path

    def __post_init__(self) -> None:
        self.videos, self.cache = self.base / "kho video", self.base / "cache"
        self.videos.mkdir(parents=True)
        self.catalog: dict[str, Clip] = {}
        self.flags: dict[str, frozenset[str]] = {}

    def add(
        self,
        video_id: str,
        label: str = "xin_chào",
        partition: str = "train",
        track: Sequence[Any] = THREE_HOLDS,
        *,
        cached: bool = True,
        flags: frozenset[str] = frozenset(),
    ) -> Clip:
        name = f"{video_id}.mp4"
        write_video(self.videos / name, len(track))
        with (self.videos / name).open("ab") as handle:
            handle.write(video_id.encode())  # hai clip không trùng byte
        digest = hashlib.sha256((self.videos / name).read_bytes()).hexdigest()
        clip = Clip(video_id, name, digest, label, f"s-{partition}", partition, partition, "", "")
        self.catalog[video_id], self.flags[video_id] = clip, flags
        if cached:
            self.write_cache(clip, person(track))
        return clip

    def write_cache(self, clip: Clip, raw: RawLandmarks) -> None:
        video = ExtractedVideo(arrays(raw), FPS, raw, "decoder", len(raw["pose"]))
        write_cache(cache_file(self.cache, clip), video, clip.sha256)

    def workshop(self, labels: Sequence[str] = ("xin_chào",)) -> Workshop:
        gate = SourceGate(self.catalog, self.flags)
        table = {
            i: Label(
                label_id=i,
                source_label=name,
                label_vi=name.replace("_", " "),
                data_tier="core_si447",
            )
            for i, name in enumerate(labels)
        }
        clips = {
            i: [
                c
                for c in self.catalog.values()
                if c.label == name and c.signer_partition in ("train", "val")
            ]
            for i, name in enumerate(labels)
        }
        return Workshop(RefStore(self.base / "refs"), table, clips, gate, self.cache, self.videos)


BASIS = {
    "batch": "pilot-1",
    "checked_on": "2026-12-24",
    "checked_by": "Người thử",
    "source_terms": "văn bản tổng hợp dùng cho test",
    "third_party_transfer": "văn bản tổng hợp dùng cho test",
    "account_settings": "văn bản tổng hợp dùng cho test",
    "conclusion": "allowed",
    "max_entries": 2,
}


def write_basis(root: Path, *batches: dict[str, Any]) -> None:
    text = json.dumps({"batches": batches}, ensure_ascii=False)
    (root / "legal-basis.json").write_text(text, encoding="utf-8")


def picture(path: Path, seed: int = 0, side: int = 600) -> Path:
    """Ảnh "AI" tổng hợp: các ô ngẫu nhiên, khác hẳn ảnh gửi."""
    import cv2

    blocks = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8)
    image = cv2.resize(blocks, (side, side), interpolation=cv2.INTER_NEAREST)
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    return path

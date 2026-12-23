"""Cặp ảnh tổng hợp để thử Antigravity trước khi có căn cứ gửi khung thật (SN-032).

  python -m scripts.illustration_synthetic make             tạo hai bước vào thư mục thử
  python -m scripts.illustration_synthetic check BƯỚC TỆP   kiểm ảnh Antigravity trả về

Không đọc VieSign, bộ khung hay hàng đợi, không gọi mạng. Người, tay và mặt đều vẽ bằng công thức;
hình que và prompt đi qua đúng mã của lô thật nên kết quả thử có giá trị cho lô thật.
"""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ml.illustrations.jobs import JobError, check_result
from ml.illustrations.prompt import build_prompt
from ml.illustrations.stickman import (
    BROWS,
    EYES,
    FINGERS,
    IRISES,
    LIPS,
    NOSE,
    OVAL,
    PALM,
    Color,
    Image,
    draw_stickman,
)
from signora.keypoints import RAW_SHAPES, RawLandmarks

DEFAULT_OUT = Path("D:/signora-derived/illustration-synthetic")
WIDTH, HEIGHT = 1280, 960
SKIN: Color = (140, 175, 215)
SKIN_LINE: Color = (95, 130, 175)
SHIRT: Color = (70, 60, 150)
HAIR: Color = (45, 55, 70)
WALL: Color = (205, 210, 200)

Point = tuple[float, float]
Points = NDArray[np.float64]


class Hand(NamedTuple):
    wrist: Point  # pixel
    angle: float  # hướng bàn tay, độ; -90 là chỉ lên
    straight: set[int]  # ngón duỗi, 0 là ngón cái
    thumb: int  # 1: ngón cái nằm bên phải khi nhìn dọc bàn tay từ cổ tay; -1: bên trái


# (tay phải, tay trái) của người trong ảnh; tay phải nằm bên trái ảnh. Hai bước khác nhau rõ ở số
# ngón và vị trí để nhìn là biết ảnh trả về có giữ đúng tư thế không.
STEPS = (
    (Hand((430, 400), -90, {1, 2}, 1), Hand((760, 690), -190, {0, 1, 2, 3, 4}, 1)),
    (Hand((470, 640), -60, {1}, 1), Hand((900, 420), -90, {0, 1, 2, 3, 4}, -1)),
)
ELBOWS: tuple[Point, Point] = ((400, 690), (895, 720))
FACE: Points = np.array([640.0, 250.0])


def hand(pose: Hand) -> Points:
    """21 điểm theo thứ tự của MediaPipe."""
    points = np.zeros((21, 2))
    points[0] = pose.wrist

    def ray(degrees: float, length: float) -> Points:
        turn = math.radians(degrees)
        return np.array([length * math.cos(turn), length * math.sin(turn)])

    for finger in range(5):
        direction = pose.angle + pose.thumb * (45, 17, 4, -9, -22)[finger]
        base = points[0] + ray(direction, 46 if finger == 0 else 88)
        reach = (0, 26, 48, 68) if finger == 0 else (0, 34, 60, 82)
        if finger not in pose.straight:
            reach = (0, 20, 12, -4)  # ngón gập: đầu ngón quay về lòng bàn tay
        for joint, length in enumerate(reach):
            points[1 + finger * 4 + joint] = base + ray(direction, length)
    return points


def face() -> Points:
    """Chỉ các điểm hình que dùng tới có vị trí đúng; điểm còn lại nằm giữa mặt."""
    points = np.tile(FACE, (478, 1))

    def at(x: float, y: float) -> Points:
        place: Points = FACE + np.array([x, y])
        return place

    def ellipse(path: Sequence[int], centre: Point, width: float, height: float) -> None:
        nodes = path[:-1]
        for k, node in enumerate(nodes):
            turn = 2 * math.pi * k / len(nodes) - math.pi / 2
            points[node] = (
                FACE
                + centre
                + np.array([width, height])
                * (
                    math.cos(turn),
                    math.sin(turn),
                )
            )

    ellipse(OVAL, (0, 0), 88, 118)
    for eye, side in zip(EYES, (1, -1), strict=True):
        ellipse(eye, (side * 36, -18), 17, 8)
    for node, side in zip(IRISES, (-1, 1), strict=True):
        points[node] = at(side * 36, -18)
    for index, brow in enumerate(BROWS):
        side = 1 if index < 2 else -1
        for k, node in enumerate(brow):
            points[node] = at(side * (56 - 10 * k), -44 - 4 * (index % 2) - 2 * k)
    ellipse(LIPS[0], (0, 62), 32, 15)
    ellipse(LIPS[1], (0, 62), 22, 7)
    for k, node in enumerate(NOSE[0]):
        points[node] = at(0, -20 + 8 * k)
    for k, node in enumerate(NOSE[1]):
        points[node] = at(-14 + 7 * k, 32)
    return points


def figure(step: int) -> RawLandmarks:
    raw = {name: np.full(shape, np.nan, np.float32) for name, shape in RAW_SHAPES.items()}
    raw["pose"][:] = 0
    raw["pose_visibility"][:] = 0
    right, left = STEPS[step - 1]
    body: dict[int, Point] = {
        **{0: (640, 262), 11: (800, 440), 12: (480, 440)},
        **{
            13: ELBOWS[1],
            14: ELBOWS[0],
            15: left.wrist,
            16: right.wrist,
            23: (750, 920),
            24: (530, 920),
        },
    }
    size = np.array([WIDTH, HEIGHT])
    for index, place in body.items():
        raw["pose"][index, :2] = np.array(place) / size
        raw["pose_visibility"][index] = 1
    raw["right_hand"][:, :2] = hand(right) / size
    raw["left_hand"][:, :2] = hand(left) / size
    raw["face"][:, :2] = face() / size
    for name in ("right_hand", "left_hand", "face"):
        raw[name][:, 2] = 0
    return raw


def draw_frame(raw: RawLandmarks) -> Image:
    """Khung "ảnh chụp" giả: người mẫu vẽ phẳng, cùng toạ độ với hình que."""
    import cv2

    size = np.array([WIDTH, HEIGHT])
    image: Image = np.full((HEIGHT, WIDTH, 3), WALL, np.uint8)

    def spots(name: str) -> NDArray[np.int32]:
        pixels: NDArray[np.int32] = np.rint(raw[name][:, :2] * size).astype(np.int32)
        return pixels

    pose, head = spots("pose"), spots("face")
    cv2.rectangle(image, (590, 330), (690, 440), SKIN_LINE, -1)
    torso = np.array([pose[12], (590, 405), (690, 405), pose[11], pose[23], pose[24]])
    cv2.fillPoly(image, [torso], SHIRT, cv2.LINE_AA)
    for path in ((12, 14, 16), (11, 13, 15)):
        cv2.polylines(image, [pose[list(path)]], False, SHIRT, 78, cv2.LINE_AA)
    cv2.ellipse(image, (640, 225), (104, 118), 0, 0, 360, HAIR, -1, cv2.LINE_AA)
    cv2.fillPoly(image, [head[list(OVAL)]], SKIN, cv2.LINE_AA)
    for eye in EYES:
        cv2.fillPoly(image, [head[list(eye)]], (250, 250, 250), cv2.LINE_AA)
    for node in IRISES:
        cv2.circle(image, head[node].tolist(), 7, (40, 50, 60), -1, cv2.LINE_AA)
    for brow in BROWS:
        cv2.polylines(image, [head[list(brow)]], False, HAIR, 6, cv2.LINE_AA)
    for line in NOSE:
        cv2.polylines(image, [head[list(line)]], False, SKIN_LINE, 4, cv2.LINE_AA)
    cv2.fillPoly(image, [head[list(LIPS[0])]], (90, 90, 190), cv2.LINE_AA)
    cv2.fillPoly(image, [head[list(LIPS[1])]], (50, 40, 90), cv2.LINE_AA)
    for name in ("right_hand", "left_hand"):
        points = spots(name)
        cv2.fillPoly(image, [points[list(PALM)]], SKIN, cv2.LINE_AA)
        cv2.polylines(image, [points[list(PALM)]], True, SKIN, 26, cv2.LINE_AA)
        for finger in FINGERS:
            joints = [points[list(finger)[-4:]]]
            cv2.polylines(image, joints, False, SKIN_LINE, 27, cv2.LINE_AA)
            cv2.polylines(image, joints, False, SKIN, 21, cv2.LINE_AA)
    return image


def make(out: Path) -> list[Path]:
    import cv2

    if out.exists():
        raise JobError(f"{out} đã có, chọn thư mục khác hoặc tự xoá")
    folders = []
    for step in range(1, len(STEPS) + 1):
        raw = figure(step)
        folder = out / f"step-{step:02d}"
        folder.mkdir(parents=True)
        for name, image in (
            ("frame.png", draw_frame(raw)),
            ("stick.png", draw_stickman(raw, WIDTH, HEIGHT)),
        ):
            ok, data = cv2.imencode(".png", image)
            if not ok:
                raise JobError(f"không ghi được {name}")
            (folder / name).write_bytes(data.tobytes())
        prompt = build_prompt(step, len(STEPS))
        (folder / "prompt.txt").write_text(prompt, encoding="utf-8", newline="\n")
        folders.append(folder)
    return folders


def check(out: Path, step: int, file: Path) -> str:
    """Cùng phép kiểm với `illustration_jobs receive`; không ghi gì vào hàng đợi."""
    folder = out / f"step-{step:02d}"
    try:
        sent = [(folder / name).read_bytes() for name in ("frame.png", "stick.png")]
        return check_result(file.read_bytes(), sent)
    except OSError as error:
        raise JobError(f"không đọc được tệp ({type(error).__name__})") from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("make")
    result = commands.add_parser("check")
    result.add_argument("step", type=int, choices=range(1, len(STEPS) + 1))
    result.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "make":
            for folder in make(args.out):
                print(f"gửi thử từ {folder}")
        else:
            kind = check(args.out, args.step, args.file)
            print(f"Nhận được ảnh {kind}, mở được và khác ảnh đã gửi. Tư thế đúng hay sai: tự xem.")
    except JobError as error:
        print(f"Không làm được: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

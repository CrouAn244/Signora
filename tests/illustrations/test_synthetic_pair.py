"""Cặp ảnh tổng hợp để thử Antigravity: đúng dạng tệp của lô thật, không đụng dữ liệu thật."""

from pathlib import Path

import numpy as np
import pytest

from ml.illustrations.prompt import build_prompt
from ml.illustrations.stickman import RIGHT_COLORS
from scripts.illustration_synthetic import HEIGHT, STEPS, WIDTH, figure, main
from signora.keypoints import RAW_SHAPES, project
from tests.illustrations.synthetic import picture

cv2 = pytest.importorskip("cv2")


def test_pair_has_the_shape_of_a_real_job(tmp_path: Path) -> None:
    out = tmp_path / "thử nghiệm"
    assert main(["--out", str(out), "make"]) == 0
    folders = sorted(out.iterdir())
    assert [f.name for f in folders] == ["step-01", "step-02"]
    seen = set()
    for number, folder in enumerate(folders, 1):
        assert sorted(p.name for p in folder.iterdir()) == ["frame.png", "prompt.txt", "stick.png"]
        prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
        assert prompt == build_prompt(number, len(STEPS))
        for name in ("frame.png", "stick.png"):
            content = (folder / name).read_bytes()
            seen.add(content)
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == (HEIGHT, WIDTH, 3)
        # Bàn tay phải của hai ảnh nằm cùng chỗ, bên trái ảnh (không lật).
        wrist = STEPS[number - 1][0].wrist
        assert wrist[0] < WIDTH / 2
        rows, columns = np.nonzero((image == RIGHT_COLORS[1]).all(axis=2))
        assert abs(columns.mean() - wrist[0]) < 120 and abs(rows.mean() - wrist[1]) < 120
    assert len(seen) == 4


def test_figure_is_a_full_landmark_frame() -> None:
    for step in range(1, len(STEPS) + 1):
        raw = figure(step)
        assert {name: block.shape for name, block in raw.items()} == RAW_SHAPES
        points, mask = project(raw)
        assert mask[25:].all() and np.isfinite(raw["face"]).all()
        assert ((points[mask][:, :2] > 0) & (points[mask][:, :2] < 1)).all()


def test_existing_folder_is_kept_and_result_is_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    base = ["--out", str(out)]
    assert main([*base, "check", "1", str(tmp_path / "a.png")]) == 1  # chưa tạo cặp
    assert main([*base, "make"]) == 0
    assert main([*base, "make"]) == 1
    good = picture(tmp_path / "kết quả.png")
    assert main([*base, "check", "1", str(good)]) == 0
    assert "ảnh png" in capsys.readouterr().out
    assert main([*base, "check", "1", str(out / "step-01" / "frame.png")]) == 1
    assert "ảnh tham chiếu" in capsys.readouterr().err
    assert main([*base, "check", "1", str(tmp_path / "không có.png")]) == 1

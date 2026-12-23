"""Độ lệch giữa hai người gán, trên mốc tổng hợp có đáp án tính tay."""

from pathlib import Path

import pytest

from ml.sequences.annotations import Annotation, ClipInfo, Mark, save_annotation
from scripts.compare_annotations import compare, main


def _save(path: Path, clip: str, name: str, *marks: tuple[int, int]) -> None:
    item = Annotation(ClipInfo(clip, "p1", "s1", "val", name))
    for start, end in marks:
        item.add(start, end)
    save_annotation(path, item)


def test_offsets_are_signed_and_far_marks_are_not_hidden() -> None:
    first = [Mark(1000, 2000), Mark(3000, 4000), Mark(5000, 6000)]
    second = [Mark(1100, 1950), Mark(3000, 4700), Mark(5000, 6000)]
    result = compare(first, second, 300)
    assert result.offsets(0) == [100, 0, 0]
    assert result.offsets(1) == [-50, 700, 0]  # 700 vượt dung sai nhưng vẫn phải thấy
    assert result.only_first == result.only_second == ()


def test_extra_sign_does_not_shift_the_pairing() -> None:
    first = [Mark(1000, 2000), Mark(3000, 4000), Mark(5000, 6000)]
    second = [Mark(1000, 2000), Mark(2300, 2600), Mark(3050, 4000), Mark(5050, 6000)]
    result = compare(first, second, 300)
    assert result.offsets(0) == [0, 50, 50]
    assert (result.only_first, result.only_second) == ((), (Mark(2300, 2600),))
    flipped = compare(second, first, 300)
    assert flipped.only_first == (Mark(2300, 2600),) and flipped.offsets(0) == [0, -50, -50]


def test_split_sign_pairs_with_the_longer_part() -> None:
    result = compare([Mark(0, 3000)], [Mark(0, 1000), Mark(1200, 3000)], 300)
    assert result.pairs == ((Mark(0, 3000), Mark(1200, 3000)),)
    assert result.only_second == (Mark(0, 1000),)


def test_short_signs_without_overlap() -> None:
    near = compare([Mark(1000, 1200)], [Mark(1250, 1450)], 300)
    assert near.offsets(0) == [250]
    far = compare([Mark(1000, 1200)], [Mark(1400, 1600)], 300)
    assert far.pairs == () and len(far.only_first) == len(far.only_second) == 1
    assert compare([], [Mark(0, 5)], 300).only_second == (Mark(0, 5),)


def test_report_over_two_clips(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "mốc nghỉ.csv"
    _save(path, "c1.mp4", "an", (1000, 2000), (3000, 4000))
    _save(path, "c1.mp4", "duong", (1200, 2000), (3000, 4400), (6000, 7000))
    _save(path, "c2.mp4", "an", (0, 1000))
    _save(path, "c2.mp4", "duong", (40, 1000))
    _save(path, "c3.mp4", "an", (0, 1000))  # một người gán: không tính
    before = path.read_bytes()
    assert main(["--csv", str(path)]) == 0
    text = capsys.readouterr().out
    assert "an và duong: 2 clip chung" in text and "c3.mp4" not in text
    assert "chỉ duong có: 6000-7000 ms" in text
    assert text.count("xem lại:") == 2
    overall = text.split("Tất cả 2 clip")[1]
    assert "Bắt đầu: 3/3 trong dung sai, 1 lệch quá 150 ms" in overall
    assert "lệch trung vị 40 ms, tối đa 200 ms; có dấu +40 ms" in overall
    assert "Kết thúc: 2/3 trong dung sai, 1 lệch quá 150 ms" in overall
    assert "chỉ an có: 0; chỉ duong có: 1" in overall
    assert path.read_bytes() == before
    assert main(["--csv", str(path), "--annotators", "duong", "an"]) == 0
    assert "có dấu -40 ms" in capsys.readouterr().out


def test_clips_without_signs_agree(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "m.csv"
    _save(path, "c6.mp4", "an")
    _save(path, "c6.mp4", "duong")
    assert main(["--csv", str(path)]) == 0
    assert "không có ký hiệu nào ghép được" in capsys.readouterr().out


def test_needs_two_annotators(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "m.csv"
    assert main(["--csv", str(path)]) == 1
    _save(path, "c1.mp4", "an", (0, 1000))
    _save(path, "c2.mp4", "duong", (0, 1000))
    assert main(["--csv", str(path)]) == 1
    assert "hai người cùng gán" in capsys.readouterr().err
    _save(path, "c1.mp4", "duong", (0, 1000))
    _save(path, "c1.mp4", "ba", (0, 1000))
    assert main(["--csv", str(path)]) == 1
    assert "--annotators" in capsys.readouterr().err
    assert main(["--csv", str(path), "--annotators", "an", "an"]) == 1
    assert main(["--csv", str(path), "--annotators", "an", "duong"]) == 0

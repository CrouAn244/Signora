from pathlib import Path

import pytest

from ml.sequences.annotations import (
    Annotation,
    AnnotationError,
    ClipInfo,
    Mark,
    Marker,
    read_annotations,
    save_annotation,
)


def _info(clip: str = "c1.mp4", **changes: str) -> ClipInfo:
    values = {"person": "p1", "session": "s1", "split": "val", "annotator": "an"} | changes
    return ClipInfo(clip, **values)


def test_marks_are_sorted_and_never_overlap() -> None:
    item = Annotation(_info())
    item.add(2000, 3000)
    item.add(0, 1000)
    item.add(1000, 2000)  # chạm mép là hợp lệ
    assert item.marks == [Mark(0, 1000), Mark(1000, 2000), Mark(2000, 3000)]
    for start, end in ((500, 700), (2500, 4000), (0, 9000)):
        with pytest.raises(AnnotationError, match="chồng"):
            item.add(start, end)
    for start, end in ((5000, 5000), (6000, 5000), (-1, 5)):
        with pytest.raises(AnnotationError):
            item.add(start, end)
    assert len(item.marks) == 3


def test_edit_can_shrink_itself_and_failed_edit_changes_nothing() -> None:
    item = Annotation(_info())
    item.add(0, 1000)
    item.add(2000, 3000)
    item.edit(0, 100, 900)
    assert item.marks[0] == Mark(100, 900)
    with pytest.raises(AnnotationError):
        item.edit(0, 100, 2500)
    assert item.marks == [Mark(100, 900), Mark(2000, 3000)]
    item.edit(0, 4000, 5000)
    assert item.marks == [Mark(2000, 3000), Mark(4000, 5000)]


def test_saving_again_does_not_duplicate(tmp_path: Path) -> None:
    path = tmp_path / "mốc nghỉ.csv"
    item = Annotation(_info())
    item.add(0, 1000)
    item.add(2000, 3000)
    save_annotation(path, item)
    first = path.read_bytes()
    save_annotation(path, item)
    assert path.read_bytes() == first
    item.delete(0)
    save_annotation(path, item)
    assert read_annotations(path)["c1.mp4", "an"].marks == [Mark(2000, 3000)]


def test_other_clips_and_annotators_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "m.csv"
    for info in (_info(), _info(annotator="duong"), _info("c2.mp4")):
        item = Annotation(info)
        item.add(0, 1000)
        save_annotation(path, item)
    assert set(read_annotations(path)) == {
        ("c1.mp4", "an"),
        ("c1.mp4", "duong"),
        ("c2.mp4", "an"),
    }


def test_clip_without_signs_is_recorded(tmp_path: Path) -> None:
    path = tmp_path / "m.csv"
    save_annotation(path, Annotation(_info()))
    assert read_annotations(path)["c1.mp4", "an"].marks == []


def test_session_or_clip_cannot_cross_splits(tmp_path: Path) -> None:
    path = tmp_path / "m.csv"
    save_annotation(path, Annotation(_info()))
    before = path.read_bytes()
    for info in (
        _info("c2.mp4", split="test"),
        _info(session="s2", split="test", annotator="duong"),
    ):
        with pytest.raises(AnnotationError, match="val và test"):
            save_annotation(path, Annotation(info))
    assert path.read_bytes() == before
    save_annotation(path, Annotation(_info("c2.mp4", person="p2", split="test")))


def test_bad_info_and_foreign_csv(tmp_path: Path) -> None:
    with pytest.raises(AnnotationError, match="split"):
        _info(split="train")
    with pytest.raises(AnnotationError, match="person"):
        _info(person=" ")
    path = tmp_path / "m.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match="cột"):
        save_annotation(path, Annotation(_info()))
    assert path.read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_marker_keeps_start_after_mistake() -> None:
    marker = Marker(Annotation(_info()))
    with pytest.raises(AnnotationError, match="chưa có"):
        marker.end(500)
    marker.start(1000)
    with pytest.raises(AnnotationError):
        marker.end(900)
    assert marker.pending_ms == 1000
    assert marker.end(1500) == Mark(1000, 1500)
    assert marker.pending_ms is None
    with pytest.raises(AnnotationError, match="nằm trong"):
        marker.start(1200)
    marker.start(1500)

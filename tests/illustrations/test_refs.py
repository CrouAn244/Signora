import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.data.guards import LeakageError
from ml.data.manifests import load_manifest
from ml.data.viesign import REPO, default_catalog
from ml.illustrations.refs import (
    RefError,
    RefStore,
    SourceGate,
    candidates,
    rank_clips,
    read_flags,
    read_frames,
)
from ml.illustrations.steps import StepError
from tests.illustrations.synthetic import HEIGHT, THREE_HOLDS, WIDTH, Library, frame_number, person

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return Library(tmp_path / "kho tổng hợp")


def _image(data: bytes) -> Any:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def test_export_pins_the_exact_frames(library: Library) -> None:
    library.add("A0001")
    shop = library.workshop()
    state, item = shop.build(0)
    assert state == "ok" and item is not None
    assert (item.entry_id, item.set_version, item.status) == ("A0001", "v1", "pending")
    assert item.source_sha256 == library.catalog["A0001"].sha256
    for step in item.steps:
        frame, stick = shop.store.images(item, step)
        assert frame_number(_image(frame)) == step.frame_index
        assert step.t_ms == step.frame_index * 40
        assert _image(stick).shape == (HEIGHT, WIDTH, 3)
        assert b"tEXt" not in frame and b"eXIf" not in frame and b"iTXt" not in frame
    stored = (shop.store.directory(item) / "set.json").read_text(encoding="utf-8")
    assert "s-train" not in stored and "points" not in stored
    assert shop.store.current() == {0: item}


def test_clip_with_clearer_hands_wins(library: Library) -> None:
    library.add("A0001", track=[None if i % 9 == 0 else p for i, p in enumerate(THREE_HOLDS)])
    library.add("A0002")
    shop = library.workshop()
    _, item = shop.build(0)
    assert item is not None and item.entry_id == "A0002"
    assert item.alternatives == ["A0001"]


def test_waits_until_every_clip_has_cache(library: Library) -> None:
    library.add("A0001")
    second = library.add("A0002", cached=False)
    shop = library.workshop()
    assert shop.build(0) == ("missing_cache", None)
    # Clip đã trích lỗi thì không chờ nữa.
    folder = next((library.cache).glob("*"))
    (folder / "manifest-train.csv").write_text(
        f"video_id,status\n{second.video_id},error\n", encoding="utf-8"
    )
    assert shop.build(0)[0] == "ok"


def test_unclear_clip_carries_a_warning_and_handless_clip_is_skipped(library: Library) -> None:
    holes = [None if i % 3 == 0 else p for i, p in enumerate(THREE_HOLDS)]
    library.add("A0001", track=holes)
    library.add("B0001", "không_tay", track=[None] * 40)
    library.write_cache(library.catalog["B0001"], person([None] * 40, [None] * 40))
    shop = library.workshop(("xin_chào", "không_tay"))
    _, item = shop.build(0)
    assert item is not None and "thấy rõ tay" in item.warnings[0]
    assert shop.build(1) == ("no_clear_clip", None)


@pytest.mark.parametrize("partition", ["test", "unknown"])
def test_blocked_signers(library: Library, partition: str) -> None:
    library.add("A0001")
    blocked = library.add("A0002", partition=partition)
    shop = library.workshop()
    with pytest.raises(LeakageError, match="SI447-test"):
        shop.gate.check("A0002")
    _, item = shop.build(0)
    assert item is not None
    with pytest.raises(LeakageError):
        shop.rebuild(item, blocked.video_id)
    assert item.alternatives == []


def test_clip_linked_to_blocked_signer_is_rejected(library: Library) -> None:
    library.add("A0001", flags=frozenset({"test_signer_link"}))
    library.add("A0002", flags=frozenset({"decode_failed"}))
    library.add("A0003")
    twin = library.catalog["A0003"]
    library.catalog["A0009"] = type(twin)(
        "A0009", "A0009.mp4", twin.sha256, "khác", "s-test", "excluded", "test", "", ""
    )
    gate = library.workshop().gate
    for video_id in ("A0001", "A0002", "A0003", "không có"):
        with pytest.raises(LeakageError):
            gate.check(video_id)


def test_manual_steps_and_other_clip_make_new_versions(library: Library) -> None:
    library.add("A0001")
    library.add("A0002", track=[None if i % 9 == 0 else p for i, p in enumerate(THREE_HOLDS)])
    shop = library.workshop()
    _, first = shop.build(0)
    assert first is not None
    first = shop.store.review(first, True, "An")
    second = shop.rebuild(first, "A0001", [12, 20, 36, 50])
    assert (second.set_version, second.status) == ("v2", "pending")
    assert [s.frame_index for s in second.steps] == [12, 20, 36, 50]
    third = shop.rebuild(second, "A0002")
    assert (third.entry_id, third.set_version) == ("A0002", "v3")
    assert third.alternatives == ["A0001"]
    # Bản cũ dù đã duyệt cũng không còn là bản hiện hành.
    assert shop.store.current()[0] == third
    with pytest.raises(RefError, match="bản mới"):
        shop.store.review(second, True, "An")
    with pytest.raises(StepError):
        shop.rebuild(third, "A0001", [1, 2, 3])
    assert len(shop.store.all()) == 3
    assert not list(shop.store.root.glob(".tmp-*"))


def test_approval_dies_with_any_change(library: Library) -> None:
    library.add("A0001")
    shop = library.workshop()
    _, item = shop.build(0)
    assert item is not None
    with pytest.raises(RefError, match="người duyệt"):
        shop.store.review(item, True, " ")
    approved = shop.store.review(item, True, "An")
    assert shop.store.current()[0].is_approved
    path = shop.store.directory(item) / "set.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["steps"][0]["frame_sha256"] = "0" * 64
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not shop.store.current()[0].is_approved
    path.write_text(approved.model_dump_json(), encoding="utf-8")
    (shop.store.directory(item) / item.steps[1].stick_name).write_bytes(b"x")
    with pytest.raises(RefError, match="sai hash"):
        shop.store.review(item, True, "An")


def test_changed_video_is_refused(library: Library) -> None:
    clip = library.add("A0001")
    video = library.videos / clip.relative_path
    with pytest.raises(RefError, match="sai khổ"):
        read_frames(video, clip, [3], (WIDTH, HEIGHT + 2))
    with pytest.raises(RefError, match="ngắn hơn"):
        read_frames(video, clip, [500], (WIDTH, HEIGHT))
    with video.open("ab") as handle:
        handle.write(b"!")
    with pytest.raises(RefError, match="sai hash"):
        read_frames(video, clip, [3], (WIDTH, HEIGHT))


def test_ranking_prefers_visible_face(library: Library) -> None:
    plain, faced = library.add("A0001"), library.add("A0002")
    raw = person(THREE_HOLDS)
    raw["face"][:] = 0.4
    library.write_cache(faced, raw)
    ranked, missing = rank_clips([plain, faced], library.cache)
    assert [c.clip.video_id for c in ranked] == ["A0002", "A0001"] and not missing


def test_staging_never_inside_repo_or_data(tmp_path: Path) -> None:
    with pytest.raises(RefError):
        RefStore(REPO / "refs")
    with pytest.raises(RefError):
        RefStore(tmp_path / "data" / "refs")


def test_real_manifest_offers_only_allowed_clips() -> None:
    """Metadata thật (đã commit), không đọc video."""
    manifest, catalog, flags = load_manifest("app-demo"), default_catalog(), read_flags()
    found = candidates(manifest, SourceGate(catalog, flags))
    assert len(found) == 104
    chosen = [clip for clips in found.values() for clip in clips]
    assert {clip.signer_partition for clip in chosen} == {"train", "val"}
    assert not any("test_signer_link" in flags[clip.video_id] for clip in chosen)
    assert not {row.video_id for row in manifest.rows("test")} & {c.video_id for c in chosen}
    assert all(
        clip.label == manifest.labels[i].source_label for i, cs in found.items() for clip in cs
    )

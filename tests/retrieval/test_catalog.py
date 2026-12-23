import random

import pytest

from signora.retrieval.catalog import (
    CatalogError,
    Clip,
    build_catalog,
    read_inventory,
    select_clips,
)
from tests.retrieval.helpers import clip

HEADER = "relative_path,video_id,size_bytes,sha256,decode_status,meaning,metadata_status\n"


def test_version_follows_content_not_order() -> None:
    rows = [("a", clip("A1")), ("b", clip("A2")), ("b", clip("A3"))]
    shuffled = rows.copy()
    random.Random(1).shuffle(shuffled)
    assert build_catalog(rows) == build_catalog(shuffled)
    changed = [*rows[:2], ("b", clip("A3", content=b"khac"))]
    assert build_catalog(changed).version != build_catalog(rows).version


def test_inventory_skips_unlabelled_and_marks_undecodable() -> None:
    sha = "a" * 64
    text = HEADER + (
        f"A1.mp4,A1,5,{sha},expected_stop,tự_tin,labelled\n"
        f"A2.webm,A2,5,{sha},decode_error,tự_tin,labelled\n"
        f"VTV1.mp4,VTV1,5,{sha},expected_stop,,missing_row\n"
    )
    catalog = read_inventory(("\ufeff" + text).encode())
    assert {k: c.decode_ok for k, c in catalog.clips.items()} == {"A1": True, "A2": False}


@pytest.mark.parametrize("name", ["../A1.mp4", "A1.exe", "B1.mp4", "sub/A1.mp4", "A1.mp4\n"])
def test_unsafe_file_names_rejected(name: str) -> None:
    with pytest.raises(CatalogError):
        Clip("A1", name, 1, "a" * 64, True)


def test_duplicate_entry_rejected() -> None:
    with pytest.raises(CatalogError):
        build_catalog([("a", clip("A1")), ("b", clip("A1"))])


def test_variant_selection_is_stable_and_diverse() -> None:
    clips = [clip(f"W{i:04d}{code}") for code in "BNT" for i in range(5)] + [clip("A1")]
    chosen = select_clips(clips, available=lambda _: True)
    assert [c.variant_code for c in chosen] == ["B", "N", "T", None, "B", "N"]
    random.Random(2).shuffle(clips)
    assert select_clips(clips, available=lambda _: True) == chosen


def test_variant_selection_prefers_playable_and_illustrated_and_drops_copies() -> None:
    copy = clip("W0009N", content=b"trung")
    clips = [clip("W0001B"), clip("W0002N", content=b"trung"), copy, clip("W0003T")]
    chosen = select_clips(
        clips,
        available=lambda c: c.entry_id != "W0001B",
        preferred=lambda c: c.entry_id == "W0003T",
    )
    assert [c.entry_id for c in chosen] == ["W0003T", "W0002N", "W0001B"]

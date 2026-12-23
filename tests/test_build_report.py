"""Bộ dựng báo cáo: đọc Markdown đúng, giữ chỗ chưa có số, trích dẫn khớp danh mục."""

import re
from pathlib import Path

import pytest

from scripts import build_report as br

REPORT = (br.REPORT_DIR / "bao-cao.md").read_text(encoding="utf-8")
SLIDES = (br.REPORT_DIR / "slide.md").read_text(encoding="utf-8")


def test_blocks_join_lines_and_split_lists() -> None:
    blocks = br.parse_blocks("# A\n\nmột\nhai\n- x\n- y\n\n1. z\n\n|a|b|\n|---|---|\n|1|2|\n")
    assert [b.kind for b in blocks] == ["heading", "para", "bullets", "numbers", "table"]
    assert blocks[1].text == "một hai"
    assert blocks[2].items == ["x", "y"]
    assert blocks[4].rows == [["a", "b"], ["1", "2"]]


def test_inline_keeps_markers_visible_inside_other_styles() -> None:
    spans = list(br.parse_inline("**NOT VERIFIED** và [CẦN ĐIỀN: từ `a/b.md`], `x` [SỐ]"))
    assert [s.text for s in spans if s.marker] == [
        "NOT VERIFIED",
        "[CẦN ĐIỀN: từ a/b.md]",
        "[SỐ]",
    ]
    assert next(s for s in spans if s.text == "x").code


def test_repo_link_prints_path() -> None:
    assert br.plain("[audit](../data/viesign-audit.md)") == "audit (docs/data/viesign-audit.md)"
    assert br.plain("[slide.md](slide.md)") == "docs/report/slide.md"


def test_citations_match_reference_list() -> None:
    refs = (br.REPORT_DIR / "tham-khao.md").read_text(encoding="utf-8")
    listed = [int(n) for n in re.findall(r"^\[(\d+)\] ", refs, re.M)]
    cited = {int(n) for n in re.findall(r"\[(\d+)\](?!\()", REPORT)}
    assert listed == list(range(1, len(listed) + 1))
    assert cited == set(listed)


def test_every_slide_view_resolves() -> None:
    slides = br.parse_slides(SLIDES)
    blocks = br.report_blocks()
    assert [s.number for s in slides] == list(range(1, 15))
    for slide in slides:
        assert slide.bullets and slide.speech
        for view in slide.views:
            if view.startswith("ảnh "):
                assert (br.REPORT_DIR / view.removeprefix("ảnh ")).is_file()
            elif view.startswith("bảng "):
                name, _, columns = view.removeprefix("bảng ").rpartition(": ")
                br.pick_columns(br.find_table(blocks, name)[1], columns.split(", "))


def test_table_name_is_not_a_prefix_match() -> None:
    blocks = br.parse_blocks(
        "**Bảng 10. x**\n\n|a|\n|---|\n|10|\n\n**Bảng 1. y**\n\n|a|\n|---|\n|1|\n"
    )
    assert br.find_table(blocks, "Bảng 1")[1] == [["a"], ["1"]]
    with pytest.raises(ValueError, match="Không thấy bảng"):
        br.find_table(blocks, "Bảng 2")
    with pytest.raises(ValueError, match="không có cột"):
        br.pick_columns([["a"]], ["b"])


def test_column_widths_fill_table_and_keep_short_cells_whole() -> None:
    rows = [["Tập", "Mục đích", "Test"], ["a", "một câu dài " * 6, "887 / 447 / 12"]]
    widths = br.column_widths(rows, 16.0)
    assert sum(widths) == pytest.approx(16.0)
    assert widths[1] > widths[2] > widths[0]
    assert widths[2] > 2.5


def test_documents_contain_every_marker_and_number(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    pptx = pytest.importorskip("pptx")
    blocks = br.report_blocks()
    br.build_docx(blocks, tmp_path / "a.docx")
    br.build_pptx(br.parse_slides(SLIDES), blocks, tmp_path / "a.pptx")

    doc = docx.Document(str(tmp_path / "a.docx"))
    text = "\n".join(t.text or "" for t in doc.element.iter() if t.tag.endswith("}t"))
    expected = sum(s.marker for b in blocks for s in spans_of(b))
    highlighted = [e for e in doc.element.iter() if e.tag.endswith("}highlight")]
    assert len(highlighted) == expected > 0
    assert "10.553/10.553" in text and "**" not in text and "`" not in text

    deck = pptx.Presentation(str(tmp_path / "a.pptx"))
    assert len(deck.slides) == 14
    assert all(s.has_notes_slide for s in deck.slides)
    for slide in deck.slides:
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.left + shape.width <= deck.slide_width
            assert shape.top >= 0 and shape.top + shape.height <= deck.slide_height


def spans_of(block: br.Block) -> list[br.Span]:
    texts = [block.text, *block.items, *(c for row in block.rows for c in row)]
    return [s for t in texts for s in br.parse_inline(t)]

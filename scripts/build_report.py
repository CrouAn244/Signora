"""Dựng báo cáo DOCX và slide PPTX từ docs/report. Có số mới thì sửa Markdown rồi chạy lại.

Cần python-docx, python-pptx, pillow (thêm pywin32, pymupdf cho --render), cài ở venv riêng:
    D:/signora-envs/docs/Scripts/python scripts/build_report.py --out <thư mục> --render
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs" / "report"
DOCX_NAME = "Bao-cao-Signora-nhap.docx"
PPTX_NAME = "Slide-Signora-nhap.pptx"
DIAGRAM = REPORT_DIR / "so-do-he-thong.png"

TEAL, DEEP, TINT, INK, MUTED = "0A5A6E", "073E4C", "E3F0F2", "1F2D33", "51636B"
YELLOW, LINE, WHITE = "FFE066", "9DB9C0", "FFFFFF"

# ---------------------------------------------------------------- Markdown


@dataclass
class Block:
    """Một khối Markdown. kind: heading, para, quote, bullets, numbers, table, image."""

    kind: str
    text: str = ""
    level: int = 0
    items: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)


@dataclass
class Span:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    marker: bool = False
    url: str = ""


MARKER = r"\[CẦN ĐIỀN[^\]]*\]|\[SỐ\]|NOT VERIFIED"
_INLINE = re.compile(
    rf"(?P<marker>{MARKER})|`(?P<code>[^`]+)`|\*\*(?P<bold>.+?)\*\*|\*(?P<italic>[^*]+)\*"
    r"|<(?P<auto>https?://[^>]+)>|\[(?P<label>[^\]]+)\]\((?P<url>[^)]+)\)"
)
_START = re.compile(r"#{1,6} |[-*] |\d+\. |\||>|!\[|---+$|\*\*Trình bày:\*\*|\[\d+\] ")


def parse_blocks(text: str) -> list[Block]:
    """Đọc phần Markdown mà báo cáo dùng; đoạn văn nhiều dòng được nối lại."""
    lines = text.splitlines()
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        i += 1
        if not line or re.fullmatch(r"---+", line):
            continue
        if m := re.match(r"(#{1,6}) (.+)", line):
            blocks.append(Block("heading", m[2], level=len(m[1])))
        elif m := re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line):
            blocks.append(Block("image", m[1], items=[m[2]]))
        elif line.startswith("|"):
            rows = [line]
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i].rstrip())
                i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            blocks.append(Block("table", rows=[cells[0], *cells[2:]]))
        elif m := re.match(r"([-*]|\d+\.) (.+)", line):
            kind = "bullets" if m[1] in "-*" else "numbers"
            if not (blocks and blocks[-1].kind == kind and lines[i - 2].strip()):
                blocks.append(Block(kind))
            blocks[-1].items.append(m[2])
        else:
            kind = "quote" if line.startswith(">") else "para"
            parts = [line.lstrip("> ")]
            while i < len(lines) and lines[i].strip() and not _START.match(lines[i]):
                parts.append(lines[i].strip())
                i += 1
            blocks.append(Block(kind, " ".join(parts)))
    return blocks


def parse_inline(text: str, base: Span | None = None) -> Iterator[Span]:
    base = base or Span("")

    def span(value: str, **changes: Any) -> Span:
        return Span(**{**base.__dict__, "text": value, **changes})

    pos = 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            yield span(text[pos : m.start()])
        pos = m.end()
        if m["marker"]:
            # Trong chỗ cần điền vẫn có `đường dẫn`; bỏ dấu ` để cả cụm cùng một kiểu.
            yield span(m["marker"].replace("`", ""), marker=True)
        elif m["code"]:
            yield span(m["code"], code=True, marker=bool(re.fullmatch(MARKER, m["code"])))
        elif m["bold"]:
            yield from parse_inline(m["bold"], span("", bold=True))
        elif m["italic"]:
            yield from parse_inline(m["italic"], span("", italic=True))
        elif m["auto"]:
            yield span(m["auto"], url=m["auto"])
        else:
            url = m["url"]
            label = m["label"]
            if url.startswith("http"):
                yield span(label, url=url)
            else:  # đường dẫn trong repo: bản in không bấm được nên ghi rõ tệp
                path = repo_path(url)
                yield span(path if label == Path(url).name else f"{label} ({path})")
    if pos < len(text):
        yield span(text[pos:])


def repo_path(url: str) -> str:
    target = (REPORT_DIR / url).resolve()
    return target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else url


def plain(text: str) -> str:
    return "".join(s.text for s in parse_inline(text))


def find_table(blocks: list[Block], name: str) -> tuple[str, list[list[str]]]:
    """Bảng đầu tiên sau tiêu đề hoặc chú thích chứa `name`. Trả về (chú thích, các hàng)."""
    title = ""
    for b in blocks:
        if b.kind == "heading" or (b.kind == "para" and b.text.startswith("**Bảng")):
            title = plain(b.text)
        elif b.kind == "table" and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", title):
            return title, b.rows
    raise ValueError(f"Không thấy bảng '{name}' trong báo cáo")


def pick_columns(rows: list[list[str]], names: list[str]) -> list[list[str]]:
    missing = [n for n in names if n not in rows[0]]
    if missing:
        raise ValueError(f"Bảng không có cột {missing}; đang có {rows[0]}")
    index = [rows[0].index(n) for n in names]
    return [[r[k] for k in index] for r in rows]


def report_blocks() -> list[Block]:
    """Báo cáo, với danh mục tham khảo chép vào cuối."""
    blocks = parse_blocks((REPORT_DIR / "bao-cao.md").read_text(encoding="utf-8"))
    refs = parse_blocks((REPORT_DIR / "tham-khao.md").read_text(encoding="utf-8"))
    cut = next(i for i, b in enumerate(blocks) if b.text == "Tài liệu tham khảo")
    start = next(i for i, b in enumerate(refs) if b.text == "Danh mục")
    end = next(i for i, b in enumerate(refs) if b.text == "Cách đối chiếu")
    listed = refs[start + 1 : end]
    for b in listed:
        b.level += b.kind == "heading"  # nhóm nguồn không cần có mặt trong mục lục
    # Đoạn mở đầu của tham-khao.md nói về tệp trong repo; chỉ đoạn cuối dành cho bản in.
    return [*blocks[: cut + 1], refs[start - 1], *listed]


@dataclass
class Slide:
    number: int
    title: str
    views: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    speech: str = ""


def parse_slides(text: str) -> list[Slide]:
    slides: list[Slide] = []
    for b in parse_blocks(text):
        if b.kind == "heading":
            m = re.fullmatch(r"Slide (\d+)\. (.+)", b.text)
            if m:
                slides.append(Slide(int(m[1]), m[2]))
            elif slides:
                break  # hết phần dàn ý, sang kịch bản demo
        elif slides and b.kind == "bullets":
            slides[-1].bullets += b.items
        elif slides and b.text.startswith("**Trình bày:**"):
            slides[-1].views.append(b.text.removeprefix("**Trình bày:**").strip())
        elif slides and b.text.startswith("**Lời nói:**"):
            slides[-1].speech = plain(b.text.removeprefix("**Lời nói:**")).strip()
    return slides


# ---------------------------------------------------------------- Sơ đồ

# (x, y, rộng, cao, chữ, kiểu) theo lưới 124 x 46; kiểu: panel, main, side.
BOXES = [
    (0, 0, 50, 46, "Ứng dụng Windows", "panel"),
    (3, 8, 20, 12, "Camera hoặc\ntệp video", "side"),
    (3, 28, 20, 12, "MediaPipe Holistic\nlấy 67 điểm mốc", "side"),
    (28, 18, 19, 12, "Màn hình\nứng dụng", "main"),
    (68, 0, 56, 46, "Dịch vụ trong Docker, chỉ mở trên máy", "panel"),
    (72, 18, 19, 12, "API (FastAPI)\nvà mô hình", "main"),
    (99, 7, 22, 10, "PostgreSQL\n+ pgvector", "side"),
    (99, 20, 22, 10, "MLflow\nlưu lần chạy", "side"),
    (99, 33, 22, 10, "Prometheus,\nGrafana", "side"),
]
# (x1, y1, x2, y2, nhãn phía trên)
ARROWS = [
    (13, 20, 13, 28, ""),
    (23, 34, 28, 26, ""),
    (47, 22, 72, 22, "toạ độ, văn bản"),
    (72, 27, 47, 27, "từ, clip"),
    (91, 21, 99, 12, ""),
    (99, 38, 91, 27, ""),
]


def draw_diagram(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    k = 14
    image = Image.new("RGB", (124 * k + 2, 46 * k + 2), "white")
    draw = ImageDraw.Draw(image)

    def font(size: int, bold: bool = False) -> Any:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)

    for x, y, w, h, text, style in BOXES:
        box = (x * k, y * k, (x + w) * k, (y + h) * k)
        fill = {"panel": TINT, "main": TEAL, "side": WHITE}[style]
        outline = None if style == "panel" else f"#{TEAL}"
        draw.rounded_rectangle(box, 14, fill=f"#{fill}", outline=outline, width=2)
        if style == "panel":
            draw.text((box[0] + 18, box[1] + 14), text, f"#{DEEP}", font(26, True))
        else:
            center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            color = f"#{WHITE if style == 'main' else INK}"
            draw.multiline_text(center, text, color, font(25), anchor="mm", align="center")
    for x1, y1, x2, y2, label in ARROWS:
        a, b = (x1 * k, y1 * k), (x2 * k, y2 * k)
        draw.line((a, b), f"#{INK}", 3)
        length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        base = (b[0] - 14 * ux, b[1] - 14 * uy)
        head = [b, (base[0] - 7 * uy, base[1] + 7 * ux), (base[0] + 7 * uy, base[1] - 7 * ux)]
        draw.polygon(head, f"#{INK}")
        if label:
            middle = ((a[0] + b[0]) / 2, a[1] - 8)
            draw.text(middle, label, f"#{INK}", font(22), anchor="mb")
    image.save(path)


# ---------------------------------------------------------------- DOCX


def build_docx(blocks: list[Block], target: Path) -> None:
    import docx
    from docx.enum.section import WD_SECTION
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.text import (
        WD_ALIGN_PARAGRAPH,
        WD_COLOR_INDEX,
        WD_TAB_ALIGNMENT,
        WD_TAB_LEADER,
    )
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = docx.Document()

    def element(tag: str, **attrs: str) -> Any:
        node = OxmlElement(tag)
        for name, value in attrs.items():
            node.set(qn(name.replace("_", ":")), value)
        return node

    def setup_styles() -> None:
        sizes = {"Normal": 13, "Title": 22, "Heading 1": 16, "Heading 2": 14, "Heading 3": 13}
        for name in [*sizes, "List Bullet", "List Number", "Caption"]:
            style = doc.styles[name]
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            for key in list(fonts.attrib):
                if "Theme" in key:
                    del fonts.attrib[key]
            for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                fonts.set(qn(key), "Times New Roman")
            if name in sizes:
                style.font.size = Pt(sizes[name])
            if name.startswith("Heading"):
                style.font.bold = True
                style.font.italic = False
                style.font.color.rgb = RGBColor.from_string(DEEP)
                style.paragraph_format.space_before = Pt(18 if name.endswith("1") else 12)
                style.paragraph_format.space_after = Pt(6)
                style.paragraph_format.keep_with_next = True
        caption = doc.styles["Caption"]
        caption.font.size, caption.font.bold = Pt(12), True
        caption.font.color.rgb = RGBColor.from_string(INK)
        caption.paragraph_format.space_before = Pt(8)
        caption.paragraph_format.space_after = Pt(4)
        for level in (1, 2):
            toc = doc.styles.add_style(f"toc {level}", WD_STYLE_TYPE.PARAGRAPH, builtin=True)
            toc.base_style, toc.font.size = doc.styles["Normal"], Pt(12)
            toc.paragraph_format.space_after, toc.paragraph_format.line_spacing = Pt(1.5), 1.0
            toc.paragraph_format.left_indent = Cm(0.6 * (level - 1))
            toc.paragraph_format.tab_stops.add_tab_stop(
                Cm(16), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
        body = doc.styles["Normal"].paragraph_format
        body.space_after, body.line_spacing = Pt(6), 1.25
        for lang in doc.styles.element.iter(qn("w:lang")):
            lang.set(qn("w:val"), "vi-VN")

    def add_field(paragraph: Any, code: str, shown: str = "") -> None:
        for kind in ("begin", "separate", "end"):
            run = paragraph.add_run()
            run._r.append(element("w:fldChar", w_fldCharType=kind))
            if kind == "begin":
                instr = element("w:instrText")
                instr.set(qn("xml:space"), "preserve")
                instr.text = code
                paragraph.add_run()._r.append(instr)
            elif kind == "separate" and shown:
                paragraph.add_run(shown)

    def add_text(paragraph: Any, text: str, size: float | None = None, bold: bool = False) -> None:
        for s in parse_inline(text):
            run = paragraph.add_run(s.text)
            run.bold = (s.bold or bold or s.marker) or None
            run.italic = s.italic or None
            if size:
                run.font.size = Pt(size)
            if s.code:
                run.font.name = "Consolas"
                run.font.size = Pt((size or 13) - 1.5)
            if s.marker:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            if s.url:
                rel = paragraph.part.relate_to(
                    s.url,
                    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                    is_external=True,
                )
                run.font.color.rgb = RGBColor.from_string(TEAL)
                run.font.underline = True
                link = element("w:hyperlink", r_id=rel)
                run._r.addprevious(link)
                link.append(run._r)

    def shade(cell: Any, color: str) -> None:
        cell._tc.get_or_add_tcPr().append(
            element("w:shd", w_val="clear", w_color="auto", w_fill=color)
        )

    def add_table(rows: list[list[str]], *, info: bool = False) -> None:
        columns = len(rows[0])
        size = 13.0 if info else 10.0 if columns > 5 else 11.0
        table = doc.add_table(rows=0, cols=columns)
        table.style = "Table Grid"
        table.autofit = False
        widths = [Cm(w) for w in ([5.0, 11.0] if info else column_widths(rows, 16.0))]
        for r, values in enumerate(rows):
            row = table.add_row()
            row._tr.get_or_add_trPr().append(element("w:cantSplit"))
            head = r == 0 and not info
            if head:
                row._tr.get_or_add_trPr().append(element("w:tblHeader"))
            for c, value in enumerate(values):
                cell = row.cells[c]
                cell.width = widths[c]
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.line_spacing = 1.0
                # Giữ bảng ngắn liền một trang; bảng dài được ngắt giữa các hàng.
                paragraph.paragraph_format.keep_with_next = head or (
                    len(rows) <= 7 and r < len(rows) - 1
                )
                add_text(paragraph, value, size, bold=head or (info and c == 0))
                if head:
                    shade(cell, TINT)
        borders = element("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            borders.append(element(f"w:{side}", w_val="single", w_sz="4", w_color=LINE))
        table._tbl.tblPr.append(borders)
        for grid, width in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths, strict=True):
            grid.set(qn("w:w"), str(int(width.twips)))
        gap = doc.add_paragraph()
        gap.paragraph_format.space_after = Pt(4)
        gap.paragraph_format.line_spacing = 0.6

    def new_numbering() -> str:
        """Mỗi danh sách đánh số bắt đầu lại từ 1."""
        numbering = doc.part.numbering_part.element
        style_num = doc.styles["List Number"].element.pPr.numPr.numId.val
        abstract = next(n for n in numbering.num_lst if n.numId == style_num).abstractNumId.val
        num = numbering.add_num(abstract)
        num.add_lvlOverride(ilvl=0).add_startOverride(1)
        return str(num.numId)

    def add_block(b: Block) -> None:
        if b.kind == "heading":
            doc.add_heading(plain(b.text), level=min(b.level - 1, 3))
        elif b.kind == "table":
            add_table(b.rows)
        elif b.kind == "image":
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            picture = paragraph.add_run().add_picture(str(REPORT_DIR / b.items[0]), width=Cm(15.5))
            picture._inline.docPr.set("descr", b.text)
        elif b.kind in ("bullets", "numbers"):
            num_id = new_numbering() if b.kind == "numbers" else ""
            for item in b.items:
                style = "List Number" if num_id else "List Bullet"
                paragraph = doc.add_paragraph(style=style)
                paragraph.paragraph_format.space_after = Pt(3)
                if num_id:
                    props = paragraph._p.get_or_add_pPr().get_or_add_numPr()
                    props.get_or_add_ilvl().val = 0
                    props.get_or_add_numId().val = int(num_id)
                add_text(paragraph, item)
        elif b.kind == "quote":
            paragraph = doc.add_paragraph()
            box = element("w:pBdr")
            for side in ("top", "left", "bottom", "right"):
                box.append(
                    element(f"w:{side}", w_val="single", w_sz="6", w_space="6", w_color=TEAL)
                )
            paragraph._p.get_or_add_pPr().append(box)
            add_text(paragraph, b.text, 12)
        elif b.text.startswith("**Bảng"):
            add_text(doc.add_paragraph(style="Caption"), b.text, 12)
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
        else:
            paragraph = doc.add_paragraph()
            if re.fullmatch(r"\*[^*]+\*", b.text):  # chú thích hình
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_text(paragraph, b.text, 12)
                return
            if re.match(r"\[\d+\] ", b.text):
                paragraph.paragraph_format.left_indent = Cm(1.0)
                paragraph.paragraph_format.first_line_indent = Cm(-1.0)
                paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
            add_text(paragraph, re.sub(r"^(\[\d+\]) ", r"\1\t", b.text))

    setup_styles()
    page = doc.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.left_margin, page.right_margin = Cm(3), Cm(2)
    page.top_margin = page.bottom_margin = Cm(2.2)

    # Trang bìa: tiêu đề, bảng thông tin và khung "bản nháp" đứng trước mục đầu tiên.
    first = next(i for i, b in enumerate(blocks) if b.kind == "heading" and b.level == 2)
    title = plain(blocks[0].text).split(": ", 1)
    for text, size, space in (
        ("HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", 14, 90),
        (title[0].upper(), 20, 12),
        (title[-1], 18, 48),
    ):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(space)
        run = paragraph.add_run(text)
        run.bold, run.font.size = True, Pt(size)
        run.font.color.rgb = RGBColor.from_string(DEEP)
    for b in blocks[1:first]:
        if b.kind == "table":
            add_table([r for r in b.rows if any(r)], info=True)
        else:
            add_block(b)

    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.footer.is_linked_to_previous = False
    footer = body.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer, "PAGE")
    contents = doc.add_paragraph()
    run = contents.add_run("Mục lục")
    run.bold, run.font.size = True, Pt(16)
    run.font.color.rgb = RGBColor.from_string(DEEP)
    hint = "Bấm chuột phải, chọn Update Field để hiện mục lục."
    add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z', hint)
    for b, after in zip(blocks[first:], [*blocks[first + 1 :], Block("")], strict=True):
        add_block(b)
        if b is blocks[first]:
            doc.paragraphs[-1].paragraph_format.page_break_before = True
        if after.kind == "table" and b.kind == "para":  # lời dẫn đi cùng bảng
            doc.paragraphs[-1].paragraph_format.keep_with_next = True

    doc.core_properties.title = plain(blocks[0].text)
    doc.core_properties.author = "Nhóm 10"
    doc.core_properties.comments = ""
    doc.save(str(target))


def column_widths(rows: list[list[str]], total: float) -> list[float]:
    """Chia bề rộng (cm): đủ cho từ dài nhất trước, rồi bù cột còn thiếu chỗ, dư thì chia đều."""
    columns = [[plain(v) for v in col] for col in zip(*rows, strict=True)]

    def need(text: str) -> float:
        # NOT VERIFIED và [CẦN ĐIỀN] in hoa đậm nên rộng hơn chữ thường.
        wide = sum(c.isupper() for c in text) > len(text) / 2
        return (0.26 if wide else 0.185) * min(len(text), 60) + 0.6

    def floor(col: list[str], keep_short: bool) -> float:
        # Ô ngắn như "887 / 447 / 12" hay "NOT VERIFIED" nên nằm trọn một dòng.
        short = [v for v in col if keep_short and len(v) <= 16 and re.search(r"\d|VERI|CẦN", v)]
        return min(max(need(w) for w in [*short, *" ".join(col).split()]), total / 3)

    widths = [floor(col, True) for col in columns]
    if sum(widths) > total:
        widths = [floor(col, False) for col in columns]
    if sum(widths) > total:
        return [w * total / sum(widths) for w in widths]
    lack = [max(max(map(need, col)) - w, 0.0) for col, w in zip(columns, widths, strict=True)]
    share = min(1.0, (total - sum(widths)) / (sum(lack) or 1.0))
    widths = [w + share * x for w, x in zip(widths, lack, strict=True)]
    return [w + (total - sum(widths)) / len(widths) for w in widths]


# ---------------------------------------------------------------- PPTX


def fit_size(text: str, width: float, height: float, largest: int, smallest: int = 14) -> int:
    """Cỡ chữ lớn nhất vừa khung (inch), ước lượng theo bề rộng trung bình của Calibri."""
    for size in range(largest, smallest, -1):
        per_line = max(1, int(width * 72 / (size * 0.52)))
        lines = sum(-(-max(len(p), 1) // per_line) for p in text.split("\n"))
        if lines * size * 1.25 / 72 <= height:
            return size
    return smallest


def build_pptx(slides: list[Slide], report: list[Block], target: Path) -> None:
    from pptx import Presentation  # type: ignore[import-not-found,import-untyped,unused-ignore]
    from pptx.enum.dml import MSO_THEME_COLOR as THEME  # type: ignore[import-not-found,import-untyped]
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # type: ignore[import-not-found,import-untyped]
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # type: ignore[import-not-found,import-untyped]
    from pptx.oxml import parse_xml  # type: ignore[import-not-found,import-untyped]
    from pptx.oxml.ns import nsdecls, qn  # type: ignore[import-not-found,import-untyped]
    from pptx.util import Inches, Pt  # type: ignore[import-not-found,import-untyped]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    left, wide, top = 0.6, 12.13, 1.65

    dk1, lt1, dk2 = THEME.TEXT_1, THEME.BACKGROUND_1, THEME.TEXT_2
    lt2, accent = THEME.BACKGROUND_2, THEME.ACCENT_1

    def setup_theme() -> None:
        master = prs.slide_master
        rel = next(r for r in master.part.rels.values() if r.reltype.endswith("/theme"))
        xml = rel.target_part.blob.decode("utf-8")
        colors = {
            "dk1": INK, "lt1": WHITE, "dk2": DEEP, "lt2": TINT, "accent1": TEAL,
            "accent2": "E07A3F", "accent3": MUTED, "accent4": LINE, "accent5": "F0B429",
            "accent6": "3E8E7E", "hlink": TEAL, "folHlink": MUTED,
        }  # fmt: skip
        for name, value in colors.items():
            new = f'<a:{name}><a:srgbClr val="{value}"/></a:{name}>'
            xml = re.sub(rf"<a:{name}>.*?</a:{name}>", new, xml, flags=re.S)
        xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=)"[^"]*"', r'\1"Calibri"', xml)
        # Chữ gắn lang="vi-VN" lấy phông của mục Viet, mặc định là Arial và Times New Roman.
        xml = re.sub(r'(script="Viet" typeface=)"[^"]*"', r'\1"Calibri"', xml)
        rel.target_part._blob = xml.encode("utf-8")

    def setup_layouts() -> tuple[Any, Any]:
        layouts = prs.slide_layouts
        cover, content = layouts[0], layouts[5]
        for layout in list(layouts):
            if layout not in (cover, content):
                layouts.remove(layout)
        cover.name, content.name = "Bìa", "Nội dung"
        for layout in (prs.slide_master, cover, content):
            for shape in list(layout.placeholders):
                kind = shape.placeholder_format.type
                if "TITLE" in str(kind) and "SUB" not in str(kind):
                    is_cover = layout is cover
                    place(shape, left, 1.7 if is_cover else 0.45, wide, 2.4 if is_cover else 0.95)
                    style_title(shape, 40 if is_cover else 34, lt1 if is_cover else dk2)
                elif "SUBTITLE" in str(kind):
                    place(shape, left, 4.5, wide, 1.5)
                elif layout is not prs.slide_master:
                    shape._element.getparent().remove(shape._element)
        cover.background.fill.solid()
        cover.background.fill.fore_color.theme_color = dk2
        # python-pptx không thêm được shape vào layout nên số trang chèn bằng XML.
        content.shapes._spTree.append(
            parse_xml(
                f'<p:sp {nsdecls("p", "a")}><p:nvSpPr><p:cNvPr id="90" name="Số trang"/>'
                '<p:cNvSpPr txBox="1"/><p:nvPr userDrawn="1"/></p:nvSpPr><p:spPr><a:xfrm>'
                f'<a:off x="{Inches(12.0)}" y="{Inches(6.95)}"/>'
                f'<a:ext cx="{Inches(0.73)}" cy="{Inches(0.35)}"/></a:xfrm>'
                '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody>'
                '<a:bodyPr lIns="0" rIns="0"/><a:p><a:pPr algn="r"/><a:fld '
                'id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum"><a:rPr lang="vi-VN" '
                'sz="1200"><a:solidFill><a:schemeClr val="accent3"/></a:solidFill></a:rPr>'
                "<a:t>#</a:t></a:fld></a:p></p:txBody></p:sp>"
            )
        )
        return cover, content

    def place(shape: Any, x: float, y: float, w: float, h: float) -> None:
        shape.left, shape.top, shape.width, shape.height = map(Inches, (x, y, w, h))

    def style_title(shape: Any, size: int, color: Any) -> None:
        body = shape.text_frame._txBody
        for old in body.findall(qn("a:lstStyle")):
            body.remove(old)
        name = {lt1: "bg1", dk2: "tx2"}[color]
        body.insert(
            1,
            parse_xml(
                f'<a:lstStyle {nsdecls("a")}><a:lvl1pPr algn="l"><a:defRPr sz="{size}00" b="1">'
                f'<a:solidFill><a:schemeClr val="{name}"/></a:solidFill></a:defRPr></a:lvl1pPr>'
                "</a:lstStyle>"
            ),
        )
        frame = shape.text_frame
        frame.margin_left = 0
        frame.vertical_anchor = MSO_ANCHOR.BOTTOM if size == 40 else MSO_ANCHOR.MIDDLE

    def write(
        frame: Any,
        text: str,
        size: int,
        color: Any = dk1,
        *,
        bold: bool = False,
        center: bool = False,
    ) -> None:
        frame.word_wrap = True
        for n, line in enumerate(text.split("\n")):
            paragraph = frame.paragraphs[0] if n == 0 else frame.add_paragraph()
            if center:
                paragraph.alignment = PP_ALIGN.CENTER
            for s in parse_inline(line):
                run = paragraph.add_run()
                run.text = s.text
                run.font.size = Pt(size)
                run.font.bold = s.bold or bold or s.marker
                run.font.color.theme_color = dk1 if s.marker else color
                run._r.get_or_add_rPr().set("lang", "vi-VN")
                if s.marker:
                    fill = f'<a:highlight {nsdecls("a")}><a:srgbClr val="{YELLOW}"/></a:highlight>'
                    solid = run._r.rPr.find(qn("a:solidFill"))
                    solid.addnext(parse_xml(fill))

    def textbox(
        slide: Any, x: float, y: float, w: float, h: float, text: str, size: int, **style: Any
    ) -> Any:
        box = slide.shapes.add_textbox(*map(Inches, (x, y, w, h)))
        frame = box.text_frame
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        frame.vertical_anchor = style.pop("anchor", MSO_ANCHOR.TOP)
        write(frame, text, size, **style)
        return box

    def card(
        slide: Any, x: float, y: float, w: float, h: float, fill: Any, line: Any = None
    ) -> Any:
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *map(Inches, (x, y, w, h)))
        shape.adjustments[0] = 0.12 / min(w, h)
        shape.fill.solid()
        shape.fill.fore_color.theme_color = fill
        shape.shadow.inherit = False
        if line is None:
            shape.line.fill.background()
        else:
            shape.line.color.theme_color = line
            shape.line.width = Pt(1.5)
        return shape

    def rows_view(slide: Any, items: list[str], x: float, y: float, w: float, h: float) -> None:
        """Mỗi ý một hàng, có số thứ tự trong vòng tròn."""
        if len(items) == 1:
            size = fit_size(plain(items[0]), w, h - 0.3, 20)
            textbox(slide, x, y + 0.15, w, h - 0.3, items[0], size)
            return
        step = min(h / max(len(items), 1), 1.55)
        size = min(fit_size(plain(i), w - 0.9, step - 0.25, 22) for i in items)
        for n, item in enumerate(items):
            center = y + step * n + step / 2
            dot = slide.shapes.add_shape(
                MSO_SHAPE.OVAL, *map(Inches, (x, center - 0.29, 0.58, 0.58))
            )
            dot.fill.solid()
            dot.fill.fore_color.theme_color = accent
            dot.line.fill.background()
            dot.shadow.inherit = False
            dot.text_frame.margin_left = dot.text_frame.margin_right = 0
            write(dot.text_frame, str(n + 1), 18, lt1, bold=True, center=True)
            textbox(
                slide, x + 0.85, center - step / 2, w - 0.85, step, item, size,
                anchor=MSO_ANCHOR.MIDDLE,
            )  # fmt: skip

    def stats_view(slide: Any, items: list[str]) -> None:
        gap = 0.35
        w = (wide - gap * (len(items) - 1)) / len(items)
        numbers = [re.match(r"\*\*(.+?)\*\* ?(.*)", i) for i in items]
        size = min(int((w - 0.6) * 72 / (0.6 * len(m[1]))) for m in numbers if m)
        size = min(size, 66)
        for n, m in enumerate(numbers):
            if m is None:
                raise ValueError(f"'số lớn' cần mỗi ý mở đầu bằng **số**: {items[n]}")
            x = left + n * (w + gap)
            card(slide, x, top + 0.45, w, 3.5, lt2)
            textbox(
                slide, x + 0.3, top + 0.75, w - 0.6, 1.3, m[1], size,
                color=accent, bold=True, anchor=MSO_ANCHOR.MIDDLE,
            )  # fmt: skip
            textbox(slide, x + 0.3, top + 2.25, w - 0.6, 1.9, m[2], 20)

    def columns_view(slide: Any, items: list[str]) -> None:
        w = (wide - 0.4) / 2
        for n, item in enumerate(items):
            head, _, rest = item.partition(": ")
            points = [p.strip()[:1].upper() + p.strip()[1:] for p in rest.split(";")]
            x = left + n * (w + 0.4)
            dark = n == 0
            card(slide, x, top, w, 4.5, accent if dark else lt2)
            color = lt1 if dark else dk1
            textbox(slide, x + 0.4, top + 0.35, w - 0.8, 0.6, head, 28, color=color, bold=True)
            box = textbox(
                slide, x + 0.4, top + 1.15, w - 0.8, 3.4, "\n".join(points), 22, color=color
            )
            for paragraph in box.text_frame.paragraphs:
                paragraph.space_after = Pt(12)
                props = paragraph._p.get_or_add_pPr()
                props.set("marL", str(Inches(0.3)))
                props.set("indent", str(-Inches(0.3)))
                props.append(parse_xml(f'<a:buChar {nsdecls("a")} char="•"/>'))

    def diagram_view(slide: Any, items: list[str]) -> None:
        k = wide / 124
        y0 = 1.5
        for x, y, w, h, text, style in BOXES:
            fill = {"panel": lt2, "main": accent, "side": lt1}[style]
            px, py, pw, ph = left + x * k, y0 + y * k, w * k, h * k
            shape = card(slide, px, py, pw, ph, fill, None if style == "panel" else accent)
            if style == "panel":
                textbox(slide, px + 0.2, py + 0.12, pw - 0.4, 0.4, text, 18, color=dk2, bold=True)
            else:
                shape.text_frame.margin_left = shape.text_frame.margin_right = Inches(0.05)
                write(shape.text_frame, text, 16, lt1 if style == "main" else dk1, center=True)
        for x1, y1, x2, y2, label in ARROWS:
            ends = [Inches(v) for v in (left + x1 * k, y0 + y1 * k, left + x2 * k, y0 + y2 * k)]
            line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *ends)
            line.line.color.theme_color = dk1
            line.line.width = Pt(2)
            line.line._get_or_add_ln().append(
                parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle"/>')
            )
            if label:
                at = (left + min(x1, x2) * k, y0 + y1 * k - 0.33, abs(x2 - x1) * k, 0.3)
                textbox(slide, *at, label, 14, center=True)
        textbox(slide, left, 6.2, wide, 0.8, "\n".join(items), 18)

    def table_view(
        slide: Any, rows: list[list[str]], x: float, y: float, w: float, title: str = ""
    ) -> float:
        """Vẽ bảng, trả về mép dưới."""
        if title:
            textbox(slide, x, y, w, 0.65, title, 16, color=dk2, bold=True, anchor=MSO_ANCHOR.BOTTOM)
            y += 0.75
        widths = column_widths(rows, w * 2.2)
        size = 14 if w < 7 else 16
        height = 0.68 if w < 7 else 0.6
        graphic = slide.shapes.add_table(
            len(rows), len(rows[0]), *map(Inches, (x, y, w, height * len(rows)))
        )
        table = graphic.table
        for c, width in enumerate(widths):
            table.columns[c].width = Inches(width / 2.2)
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                cell = table.cell(r, c)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.theme_color = accent if r == 0 else lt2 if r % 2 == 0 else lt1
                write(cell.text_frame, value, size, lt1 if r == 0 else dk1, bold=r == 0)
        return y + height * len(rows)

    def tables_view(slide: Any, slide_data: Slide) -> None:
        tables = []
        for view in slide_data.views:
            name, _, wanted = view.removeprefix("bảng ").rpartition(": ")
            title, rows = find_table(report, name)
            tables.append((title, pick_columns(rows, [c.strip() for c in wanted.split(",")])))
        if len(tables) == 1:
            title, rows = tables[0]
            bottom = table_view(slide, rows, left, top, wide)
        else:
            w = (wide - 0.4) / 2
            bottom = max(
                table_view(slide, rows, left + n * (w + 0.4), top - 0.2, w, title)
                for n, (title, rows) in enumerate(tables)
            )
        rows_view(slide, slide_data.bullets, left, bottom + 0.2, wide, 6.85 - bottom - 0.2)

    def image_view(slide: Any, slide_data: Slide, path: Path) -> None:
        picture = slide.shapes.add_picture(str(path), Inches(6.2), Inches(top), width=Inches(6.53))
        picture._element.nvPicPr.cNvPr.set("descr", "Ảnh màn hình ứng dụng, dùng hình tổng hợp")
        picture.line.color.theme_color = THEME.ACCENT_4
        below = top + picture.height / 914400 + 0.1
        note = "Ảnh chụp ứng dụng với hình người tổng hợp và API giả, không phải kết quả mô hình."
        textbox(slide, 6.2, below, 6.53, 0.5, note, 12, color=THEME.ACCENT_3)
        rows_view(slide, slide_data.bullets, left, top, 5.2, 4.6)

    setup_theme()
    cover, content = setup_layouts()
    for data in slides:
        view = data.views[0] if data.views else ""
        if data.number == 1:
            slide = prs.slides.add_slide(cover)
            slide.shapes.title.text = data.bullets[0]
            subtitle = slide.placeholders[1].text_frame
            subtitle.margin_left = 0
            draft = ["Bản nháp: ô vàng là số chưa đo"] if list_markers(report) else []
            write(subtitle, "\n".join([*data.bullets[1:], *draft]), 22, lt1)
            for paragraph in subtitle.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT
        else:
            slide = prs.slides.add_slide(content)
            slide.shapes.title.text = data.title
            if view == "số lớn":
                stats_view(slide, data.bullets)
            elif view == "hai cột":
                columns_view(slide, data.bullets)
            elif view == "sơ đồ":
                diagram_view(slide, data.bullets)
            elif view.startswith("ảnh "):
                image_view(slide, data, REPORT_DIR / view.removeprefix("ảnh "))
            elif view.startswith("bảng "):
                tables_view(slide, data)
            elif not view:
                rows_view(slide, data.bullets, left, top, wide, 4.8)
            else:
                raise ValueError(f"Slide {data.number}: không hiểu 'Trình bày: {view}'")
        slide.notes_slide.notes_text_frame.text = data.speech
    prs.core_properties.title = slides[0].bullets[0]
    prs.core_properties.author = "Nhóm 10"
    prs.save(str(target))


# ---------------------------------------------------------------- Xem thử bằng Office


def render(paths: list[Path], out: Path) -> None:
    """Cập nhật mục lục, xuất PDF và ảnh từng trang. Chỉ đóng Word/PowerPoint do hàm này mở."""
    import pymupdf  # type: ignore[import-not-found,import-untyped]
    import win32com.client  # type: ignore[import-not-found,import-untyped]

    out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        pdf = out / f"{path.stem}.pdf"
        if path.suffix == ".docx":
            word = win32com.client.DispatchEx("Word.Application")
            try:
                word.DisplayAlerts = 0
                doc = word.Documents.Open(str(path), AddToRecentFiles=False)
                for toc in doc.TablesOfContents:
                    toc.Update()
                doc.Save()
                doc.ExportAsFixedFormat(str(pdf), 17)
                doc.Close(False)
            finally:
                word.Quit(0)
        else:
            app = win32com.client.DispatchEx("PowerPoint.Application")
            try:
                deck = app.Presentations.Open(str(path), ReadOnly=True, WithWindow=False)
                deck.SaveAs(str(pdf), 32)
                deck.Close()
            finally:
                if app.Presentations.Count == 0 and not app.Visible:
                    app.Quit()
        for old in out.glob(f"{path.stem}-*.png"):
            old.unlink()
        with pymupdf.open(str(pdf)) as pages:
            for n, page in enumerate(pages, 1):
                page.get_pixmap(dpi=90).save(str(out / f"{path.stem}-{n:02}.png"))
        print(f"Xem thử: {pdf}")


def list_markers(blocks: list[Block]) -> list[str]:
    """Các chỗ [CẦN ĐIỀN] và số ô NOT VERIFIED theo từng mục, để biết còn phải làm gì."""
    found: list[str] = []
    counts: dict[str, int] = {}
    section = "Trang bìa"
    for b in blocks:
        if b.kind == "heading" and b.level > 1:
            section = plain(b.text)
        for text in [b.text, *b.items, *(c for row in b.rows for c in row)]:
            for span in parse_inline(text):
                if span.marker and span.text.startswith("[CẦN"):
                    found.append(f"{section}: {span.text}")
                elif span.marker:
                    counts[section] = counts.get(section, 0) + 1
    return found + [f"{name}: {n} chỗ NOT VERIFIED" for name, n in counts.items()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--out", type=Path, required=True, help="thư mục ghi DOCX và PPTX")
    parser.add_argument("--force", action="store_true", help="ghi đè bản đã dựng trước đó")
    parser.add_argument("--render", action="store_true", help="xuất PDF và ảnh bằng Office")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    out: Path = args.out.resolve()
    targets = [out / DOCX_NAME, out / PPTX_NAME]
    exists = [t.name for t in targets if t.exists()]
    if exists and not args.force:
        print(f"Đã có {', '.join(exists)}. Bản đó có thể đã sửa tay; thêm --force để ghi đè.")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    blocks = report_blocks()
    slides = parse_slides((REPORT_DIR / "slide.md").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=out) as tmp:  # lỗi giữa chừng thì bản cũ còn nguyên
        drafts = [Path(tmp) / t.name for t in targets]
        draw_diagram(DIAGRAM)
        build_docx(blocks, drafts[0])
        build_pptx(slides, blocks, drafts[1])
        for draft, final in zip(drafts, targets, strict=True):
            draft.replace(final)
            print(f"Đã ghi {final}")
    print("\nCòn phải điền trong báo cáo:")
    print("\n".join(f"- {line}" for line in list_markers(blocks)))
    if args.render:
        render(targets, out / "xem-thu")
    return 0


if __name__ == "__main__":
    sys.exit(main())

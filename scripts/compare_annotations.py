"""Đo độ lệch mốc giữa hai người gán trên cùng clip (SN-029).

  python -m scripts.compare_annotations --csv D:/signora-recordings/pauses.csv

Ký hiệu của hai người được ghép theo phần thời gian chung lớn nhất, giữ thứ tự, mỗi ký hiệu một cặp.
Lệch được tính trên mọi cặp, kể cả cặp vượt dung sai, để không giấu mốc lệch xa. Lệch dương nghĩa là
người thứ hai đặt mốc muộn hơn. Lệnh chỉ đọc CSV, không mở video.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from ml.sequences.annotations import Annotation, AnnotationError, Mark, read_annotations
from ml.sequences.manifest import TOLERANCE_MS

REVIEW_MS = 150  # docs/data/pause-recording.md: lệch quá mức này thì hai người nên xem lại
SIDES = ("Bắt đầu", "Kết thúc")


@dataclass(frozen=True, slots=True)
class Comparison:
    pairs: tuple[tuple[Mark, Mark], ...]
    only_first: tuple[Mark, ...]
    only_second: tuple[Mark, ...]

    def offsets(self, side: int) -> list[int]:
        """Lệch có dấu (người thứ hai trừ người thứ nhất) của mốc bắt đầu (0) hoặc kết thúc (1)."""
        if side == 0:
            return [b.start_ms - a.start_ms for a, b in self.pairs]
        return [b.end_ms - a.end_ms for a, b in self.pairs]


def compare(first: Sequence[Mark], second: Sequence[Mark], tolerance_ms: int) -> Comparison:
    """Hai ký hiệu ghép được khi có phần chung, hoặc cả hai mốc đều lệch trong dung sai."""

    def shared(a: Mark, b: Mark) -> int:
        overlap = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
        close = max(abs(a.start_ms - b.start_ms), abs(a.end_ms - b.end_ms)) <= tolerance_ms
        return max(overlap, int(close))

    left, right = sorted(first), sorted(second)
    # best[i][j]: tổng phần chung lớn nhất của left[i:] và right[j:].
    best = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in reversed(range(len(left))):
        for j in reversed(range(len(right))):
            value = shared(left[i], right[j])
            both = value + best[i + 1][j + 1] if value > 0 else 0
            best[i][j] = max(best[i + 1][j], best[i][j + 1], both)
    pairs = []
    i = j = 0
    while i < len(left) and j < len(right):
        if best[i][j] == best[i + 1][j]:
            i += 1
        elif best[i][j] == best[i][j + 1]:
            j += 1
        else:
            pairs.append((left[i], right[j]))
            i, j = i + 1, j + 1
    taken_left, taken_right = {a for a, _ in pairs}, {b for _, b in pairs}
    return Comparison(
        tuple(pairs),
        tuple(m for m in left if m not in taken_left),
        tuple(m for m in right if m not in taken_right),
    )


def shared_clips(
    found: dict[tuple[str, str], Annotation], names: Sequence[str] | None
) -> tuple[str, str, list[str]]:
    """Hai người gán và những clip cả hai cùng gán."""
    by_clip: dict[str, set[str]] = {}
    for clip, name in found:
        by_clip.setdefault(clip, set()).add(name)
    if names is None:
        names = sorted({n for people in by_clip.values() if len(people) > 1 for n in people})
        if not names:
            raise AnnotationError("chưa có clip nào được hai người cùng gán")
        if len(names) > 2:
            raise AnnotationError(f"có {len(names)} người gán, chọn hai bằng --annotators")
    first, second = names
    clips = sorted(clip for clip, people in by_clip.items() if {first, second} <= people)
    if first == second or not clips:
        raise AnnotationError(f"{first} và {second} không có clip gán chung")
    return first, second, clips


def report(
    found: dict[tuple[str, str], Annotation],
    names: Sequence[str] | None = None,
    tolerance_ms: int = TOLERANCE_MS,
) -> str:
    first, second, clips = shared_clips(found, names)
    results = {
        clip: compare(found[clip, first].marks, found[clip, second].marks, tolerance_ms)
        for clip in clips
    }
    total = Comparison(
        tuple(p for r in results.values() for p in r.pairs),
        tuple(m for r in results.values() for m in r.only_first),
        tuple(m for r in results.values() for m in r.only_second),
    )
    lines = [f"{first} và {second}: {len(clips)} clip chung, dung sai {tolerance_ms} ms"]
    for clip, result in results.items():
        lines += ["", f"{clip} ({found[clip, first].info.split})", *_table(result, tolerance_ms)]
        for name, marks in ((first, result.only_first), (second, result.only_second)):
            lines += [f"  chỉ {name} có: {m.start_ms}-{m.end_ms} ms" for m in marks]
        for a, b in result.pairs:
            if max(abs(b.start_ms - a.start_ms), abs(b.end_ms - a.end_ms)) > REVIEW_MS:
                lines.append(
                    f"  xem lại: {first} {a.start_ms}-{a.end_ms}, {second} {b.start_ms}-{b.end_ms}"
                )
    lines += ["", f"Tất cả {len(clips)} clip", *_table(total, tolerance_ms)]
    lines.append(
        f"  ký hiệu chỉ {first} có: {len(total.only_first)};"
        f" chỉ {second} có: {len(total.only_second)}"
    )
    return "\n".join(lines)


def _table(result: Comparison, tolerance_ms: int) -> list[str]:
    if not result.pairs:
        return ["  không có ký hiệu nào ghép được"]
    rows = []
    for side, title in enumerate(SIDES):
        signed = result.offsets(side)
        sizes = [abs(value) for value in signed]
        rows.append(
            f"  {title}: {sum(s <= tolerance_ms for s in sizes)}/{len(sizes)} trong dung sai,"
            f" {sum(s > REVIEW_MS for s in sizes)} lệch quá {REVIEW_MS} ms;"
            f" lệch trung vị {median(sizes):g} ms, tối đa {max(sizes)} ms;"
            f" có dấu {median(signed):+g} ms"
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--annotators", nargs=2, metavar=("NGƯỜI_1", "NGƯỜI_2"))
    parser.add_argument("--tolerance-ms", type=int, default=TOLERANCE_MS)
    args = parser.parse_args(argv)
    try:
        if not args.csv.is_file():
            raise AnnotationError(f"không thấy {args.csv}")
        print(report(read_annotations(args.csv), args.annotators, args.tolerance_ms))
    except (ValueError, OSError) as error:
        print(f"Không so được: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

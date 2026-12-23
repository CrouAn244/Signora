"""Dời luồng hình của MP4 (do OpenCV ghi) muộn hơn đầu tệp, như clip có tiếng thật."""

import struct


def delay_video(data: bytes, ms: int) -> bytes:
    def find(kind: bytes, start: int, end: int) -> tuple[int, int]:
        while start < end:
            size = struct.unpack(">I", data[start : start + 4])[0]
            if data[start + 4 : start + 8] == kind:
                return start, size
            start += size
        raise ValueError(f"không có box {kind!r}")

    def inside(box: tuple[int, int]) -> tuple[int, int]:
        return box[0] + 8, box[0] + box[1]

    moov = find(b"moov", 0, len(data))  # nằm sau mdat nên thêm byte không làm lệch chỗ mẫu hình
    mvhd = find(b"mvhd", *inside(moov))[0]
    scale = struct.unpack(">I", data[mvhd + 20 : mvhd + 24])[0]
    trak = find(b"trak", *inside(moov))
    edts = find(b"edts", *inside(trak))
    elst, size = find(b"elst", *inside(edts))
    count = struct.unpack(">I", data[elst + 12 : elst + 16])[0]
    # Thêm một đoạn trống trước đoạn hình.
    edits = struct.pack(">I4s4sI", size + 12, b"elst", data[elst + 8 : elst + 12], count + 1)
    edits += struct.pack(">IiI", ms * scale // 1000, -1, 0x10000) + data[elst + 16 : elst + size]
    out = bytearray(data[:elst] + edits + data[elst + size :])
    # Bản sao luồng không dời giữ đầu tệp ở 0, đóng vai luồng tiếng.
    twin = bytearray(data[trak[0] : trak[0] + trak[1]])
    header = find(b"tkhd", *inside(trak))[0] - trak[0]
    twin[header + 20 : header + 24] = struct.pack(">I", 2)
    end = trak[0] + trak[1] + 12
    out[end:end] = twin
    for (start, length), extra in ((trak, 12), (edts, 12), (moov, 12 + len(twin))):
        out[start : start + 4] = struct.pack(">I", length + extra)
    return bytes(out)

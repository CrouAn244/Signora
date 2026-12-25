"""Script đo độ trễ: phép tách khâu trên mốc biết trước, và một lượt ngắn qua app/API thật."""

import json
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts import measure_latency as latency
from scripts.measure_latency import REST_STAGES, WS_STAGES, Plan, Probe, Turn
from signora.contracts.results import Candidate, SegmentResult, SegmentStatus, Timing
from tests.api.support import make_manifest, wait_until


def result(end_ms: int, wait_ms: float, *, invalid: bool = False) -> SegmentResult:
    timing = Timing(wait_ms=wait_ms, normalize_ms=2, infer_ms=3, total_ms=9)
    best = Candidate(label_id=0, label_vi="bí mật", score=0.1, data_tier="core_si447")
    return SegmentResult(
        session_id="s",
        segment_id=0,
        t_start_ms=0,
        t_end_ms=end_ms,
        status=SegmentStatus.INVALID_INPUT if invalid else SegmentStatus.UNCERTAIN,
        top_k=[] if invalid else [best],
        bundle_version="b",
        model_role="app_demo",
        timing=timing,
    )


def camera(frames: int, stop: int) -> Probe:
    """Camera 100 ms một frame bắt đầu từ giây 10; mỗi frame chờ 10 ms rồi trích 30 ms."""
    probe = Probe()
    for seq in range(frames):
        at = 10 + seq / 10
        probe.captured.append(at)
        probe.frame_index.append(seq if seq <= stop else stop + 1)
        probe.seqs[seq * 100] = seq
        probe.extracted[seq * 100] = (at + 0.01, at + 0.04)
    return probe


def test_ws_stages_follow_the_deciding_frame_and_add_up() -> None:
    probe = camera(20, stop=8)
    # Phiên bắt đầu ở frame camera thứ 2 (t = 200). Đoạn hết ở frame 9, chốt ở frame 14.
    turn = Turn(result(700, 500), received=11.5, painted=11.52)
    probe.chunks = [(900, 11.3), (1200, 11.46), (1500, 11.7)]  # chunk giữa chứa frame chốt
    stages = latency.ws_stages(turn, probe, 200, rest_index=8)
    expected = {
        "wait": 500,
        "extract_queue": 10,
        "extract": 30,
        "client": 20,  # 11,44 -> 11,46
        "network": 31,  # 40 ms đi về trừ 9 ms trong server
        "server_other": 4,
        "normalize": 2,
        "infer": 3,
        "ui": 20,
        "total": 620,
        "after_boundary": 120,
        "rest_detect": 100,  # tay dừng ở frame 8, segmenter tính từ frame 9
    }
    assert stages == pytest.approx(expected)
    assert sum(stages[name] for name in WS_STAGES) == pytest.approx(stages["total"])
    assert "rest_detect" not in latency.ws_stages(turn, probe, 200, None)


def test_rest_stages_add_up() -> None:
    turn = Turn(result(700, 0), received=5.05, pressed=5.0, sent=5.01, painted=5.06)
    stages = latency.rest_stages(turn)
    assert stages["network"] == pytest.approx(31)
    assert sum(stages[name] for name in REST_STAGES) == pytest.approx(stages["total"])
    assert stages["total"] == pytest.approx(60)


def test_unusable_turns_are_counted_but_not_timed() -> None:
    good = Turn(result(0, 0), 1.0, painted=1.1)
    unseen = Turn(result(0, 0), 1.0)
    invalid = Turn(result(0, 0, invalid=True), 1.0, painted=1.1)
    assert [t.valid for t in (good, unseen, invalid)] == [True, False, False]
    problems = latency.count_problems([good, unseen, invalid], Counter(timeout=2))
    assert problems == {"timeout": 2, "invalid_input": 1, "no_paint": 1}
    part = latency.Outcome([good, unseen, invalid], [{"total": 100.0}], problems).report(2)
    assert (part["results"], part["valid"], part["complete"]) == (3, 1, False)


def test_missed_signs_are_stops_without_a_result() -> None:
    probe = Probe(seqs={i: i for i in range(12)})
    turns = [Turn(result(2, 1), 0.0), Turn(result(10, 1), 0.0)]
    probe.frame_index = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    assert latency.missed_signs(turns, probe, 0, rest_index=2) == 1
    assert latency.missed_signs([], probe, 0, rest_index=2) == 0


@pytest.mark.gui
def test_measuring_window_cannot_be_closed_by_accident() -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QWidget

    _app = QApplication.instance() or QApplication([])
    window = QWidget()
    latency.mark_measuring(window)
    assert "ĐANG ĐO" in window.windowTitle()
    flags = window.windowFlags()
    assert not flags & Qt.WindowType.WindowCloseButtonHint
    assert not flags & Qt.WindowType.WindowMinimizeButtonHint


def test_percentiles() -> None:
    assert latency.stat([]) is None
    assert latency.stat([float(i) for i in range(1, 102)]) == {
        "n": 101,
        "p50_ms": 51,
        "p95_ms": 96,
        "max_ms": 101,
    }


def test_official_run_refuses_anything_synthetic_or_untraceable() -> None:
    fake = make_manifest(vocabulary_version="synthetic-8")
    real = make_manifest(vocabulary_version="app-v1")
    weak = Plan(Path("b"), count=20, warmup=0, api_url="http://127.0.0.1:8000")
    assert len(latency.refusals(weak, fake, "abc-dirty")) == 6
    good = Plan(Path("b"), camera=0, api_url="http://127.0.0.1:8000", api_ref="sha256:1")
    assert latency.refusals(good, real, "abc") == []
    assert latency.labels(good, real)[0].startswith("CHẠY THỬ")
    assert latency.labels(Plan(Path("b"), camera=0, official=True), real) == []
    assert "BUNDLE TỔNG HỢP" in latency.labels(Plan(Path("b"), camera=0, official=True), fake)[0]


FAKE_DOCKER = """
import sys, time
if sys.argv[2] == "ps":
    print("abc123" if f"publish={sys.argv[1]}" in sys.argv else "")
else:
    assert sys.argv[-1] == "abc123"
    for used in ("0B", "512MiB", "1.5GiB", "700.4MiB"):
        print(f"\\x1b[H{used} / 2GiB\\x1b[K\\n\\x1b[J", flush=True)
    time.sleep(60)
"""


def fake_docker(folder: Path, port: str) -> tuple[str, ...]:
    """Docker chỉ có một container, mở cổng port."""
    script = folder / "docker.py"
    script.write_text(FAKE_DOCKER, encoding="utf-8")
    return sys.executable, str(script), port


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("318MiB / 512MiB", 318),
        ("\x1b[J\x1b[H1.5GiB / 2GiB\x1b[K", 1536),
        ("512KiB / 2GiB", 0.5),
        ("0B / 0B", None),
        ("-- / --", None),
        ("\x1b[K", None),
    ],
)
def test_docker_memory_units(line: str, expected: float | None) -> None:
    assert latency.parse_memory_usage(line) == expected


def test_container_memory_follows_the_published_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(latency, "DOCKER", fake_docker(tmp_path, "8000"))
    before = threading.active_count()
    started = time.monotonic()
    with latency.container_memory("http://127.0.0.1:8000") as samples:
        wait_until(lambda: len(samples) == 3, 20)
    assert samples == pytest.approx([512, 1536, 700.4])
    assert time.monotonic() - started < 40, "phải dừng docker stats, không chờ nó tự hết"
    assert threading.active_count() == before
    for other in ("http://127.0.0.1:8001", "http://192.0.2.1:8000"):
        with latency.container_memory(other) as samples:
            assert samples == []


def test_missing_docker_does_not_stop_the_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(latency, "DOCKER", ("khong-co-docker",))
    with latency.container_memory("http://127.0.0.1:8000") as samples:
        assert samples == []


def test_scripted_sign_is_cut_once_per_cycle_by_the_real_segmenter() -> None:
    import numpy as np

    from signora.contracts.bundle import SegmentationConfig
    from signora.contracts.sequence import KeypointArrays
    from signora.segmentation import PauseSegmenter

    config = SegmentationConfig()
    script = latency.scripted_sign(config.min_pause_ms)
    count = len(script)
    session = KeypointArrays(
        np.tile(script.points, (4, 1, 1)),
        np.tile(script.mask, (4, 1)),
        np.arange(4 * count, dtype=np.int64) * 33,
        script.width,
        script.height,
    )
    segments = PauseSegmenter(config, script.width, script.height).push(session)
    assert len(segments) == 4
    for i, segment in enumerate(segments):
        stopped = (i * count + latency.SIGN_FRAMES - 1) * 33
        assert 0 <= int(segment.sequence.t_ms[-1]) - stopped <= 200


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    for name in ("PySide6", "cv2", "sklearn"):
        pytest.importorskip(name)
    from ml.train.synthetic_bundle import build_synthetic_bundle

    path = tmp_path_factory.mktemp("bundle") / "b"
    build_synthetic_bundle(path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("QT_QPA_PLATFORM", "offscreen")
        patch.chdir(path.parent)  # measure() đổi cwd nếu đang ở chỗ có dấu
        yield path


@pytest.fixture(scope="module")
def output(bundle: Path) -> dict[str, Any]:
    """App Qt, API ở tiến trình riêng, bundle SVM tổng hợp; chỉ MediaPipe là bản giả."""
    from signora.keypoints import EXTRACTOR_VERSION
    from tests.desktop.synthetic import SyntheticBackend

    backend = SyntheticBackend(delay_s=0.005, extractor_version=EXTRACTOR_VERSION)
    return latency.measure(Plan(bundle, count=3, warmup=1, max_minutes=1), backend)


@pytest.mark.gui
def test_short_run_measures_both_paths(output: dict[str, Any]) -> None:
    for part, names in ((output["ws"], WS_STAGES), (output["rest"], REST_STAGES)):
        assert part["complete"] and part["valid"] >= 3, part
        assert part["errors"] == {}
        for name in (*names, "total"):
            assert part["stages"][name]["n"] == part["valid"]
            assert part["stages"][name]["p50_ms"] >= 0
    ws = output["ws"]["stages"]
    assert 480 <= ws["wait"]["p50_ms"] <= 800
    assert ws["total"]["p50_ms"] > ws["wait"]["p50_ms"] + ws["extract"]["p50_ms"]
    assert ws["extract"]["p50_ms"] >= 5
    assert 0 <= ws["rest_detect"]["p50_ms"] <= 250
    assert output["frames"]["decode"]["n"] == output["frames"]["captured"]


@pytest.mark.gui
def test_output_is_labelled_and_has_no_content(output: dict[str, Any], tmp_path: Path) -> None:
    path = latency.write_outputs(output, tmp_path)
    text = path.read_text(encoding="utf-8")
    table = path.with_suffix(".md").read_text(encoding="utf-8")
    assert output["run_kind"] == "trial" and "trial-synthetic" in path.name
    assert output["bundle"]["data_kind"] == "synthetic"
    for warning in ("CHẠY THỬ", "BUNDLE TỔNG HỢP", "HÌNH TỔNG HỢP"):
        assert warning in table
    assert output["memory"]["app_peak_mb"] > 50 and output["memory"]["api_peak_mb"] > 50
    assert json.loads(text)["bundle"]["digest"] == output["bundle"]["digest"]
    for secret in ("tổng hợp 1", "label", "points", ".mp4"):  # nhãn, keypoint, tên clip
        assert secret not in text.replace('"labels"', "") and secret not in table


@pytest.mark.gui
def test_video_against_a_running_api(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Đường đo chính thức: keypoint lấy từ bộ trích, API đã chạy sẵn, đúng bundle đã khai."""
    from ml.train.synthetic_bundle import build_synthetic_bundle
    from signora.bundle import load_bundle
    from signora.keypoints import EXTRACTOR_VERSION
    from tests.desktop.synthetic import Marks, SyntheticBackend, clip

    script = latency.scripted_sign(500)

    class Signer:
        """Người ký hiệu đều nhịp theo đồng hồ camera, không phụ thuộc nội dung clip."""

        def process(self, frame_bgr: Any, t_ms: int) -> Marks:
            index = t_ms // 33 % len(script)
            return Marks(script.points[index], script.mask[index])

        def close(self) -> None:
            pass

    class SignerBackend(SyntheticBackend):
        def create(self) -> Signer:
            return Signer()

    backend = SignerBackend(extractor_version=EXTRACTOR_VERSION)
    video = tmp_path / "riêng tư.mp4"
    video.write_bytes(clip(".mp4", 1.0))  # ngắn hơn một nhịp: phải phát lặp được
    other = tmp_path / "other"
    build_synthetic_bundle(other, seed=1)
    with latency.local_api(bundle, load_bundle(bundle).manifest) as (url, _):
        monkeypatch.setattr(latency, "DOCKER", fake_docker(tmp_path, url.rpartition(":")[2]))
        plan = Plan(bundle, count=2, warmup=1, max_minutes=1, video=video, api_url=url)
        output = latency.measure(plan, backend)
        with pytest.raises(latency.RunError, match="bundle khác"):
            latency.measure(replace(plan, bundle=other), backend)
    assert output["ws"]["complete"] and output["rest"]["complete"]
    assert output["data_kind"] == "video" and output["api"]["mode"] == "external"
    assert "rest_detect" not in output["ws"]["stages"]
    memory = output["memory"]
    assert (memory["api_peak_mb"], memory["api_source"]) == (1536, "docker_stats")
    assert "API 1536 MB (docker stats, 3 lần đọc)" in latency.render_markdown(output)
    assert output["frames"]["with_person"] == output["frames"]["extracted"]
    text = json.dumps(output, ensure_ascii=False) + latency.render_markdown(output)
    assert "riêng tư" not in text and "HÌNH TỔNG HỢP" not in text

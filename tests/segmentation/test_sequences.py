import dataclasses
import hashlib
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.data.manifests import VOCABULARIES, ManifestRow, load_manifest
from ml.data.viesign import DataError, default_catalog
from ml.sequences import evaluate as ev
from ml.sequences import manifest as sm
from ml.sequences import tune as tn
from ml.sequences.annotations import Annotation, ClipInfo, save_annotation
from ml.sequences.compose import Example, Word, active_range, compose
from ml.sequences.manifest import Item, SequenceSpec, check_specs, generate, load_specs
from signora.contracts.bundle import SegmentationConfig
from signora.contracts.interfaces import Prediction
from signora.contracts.results import Candidate, SegmentStatus
from signora.contracts.sequence import KeypointArrays
from tests.segmentation.skeleton import DOWN, Script, arrays

CONFIG = SegmentationConfig()


def _clip(item: Item) -> KeypointArrays:
    """Clip một từ tổng hợp; cỡ khung và fps khác nhau theo ID như kho thật."""
    code = int(item.video_id)
    script = Script(fps=24 if code % 2 else 30).hold(300).sign(900 + 100 * (code % 3)).hold(300)
    size, shoulder = ((460, 476), 90.0) if code % 2 else ((1280, 720), 200.0)
    return arrays(
        np.stack(script.positions), script.times(), noise=0.003, size=size, shoulder_px=shoulder
    )


def _spec(*items: tuple[int, int, int], pauses: tuple[int, ...] | None = None) -> SequenceSpec:
    built = tuple(
        Item(str(code), "", code, f"từ_{code}", "1", hold, dropout) for code, hold, dropout in items
    )
    gaps = pauses or (600, *[900] * (len(built) - 1), 900)
    return SequenceSpec("t.val.0001", "evaluation-subset", "val", 7, built, gaps)


# --- manifest ------------------------------------------------------------------------------


@pytest.mark.parametrize(("vocabulary", "role"), sm.PUBLISHED)
def test_committed_sequences_stay_inside_their_role(vocabulary: Any, role: str) -> None:
    manifest = load_manifest(vocabulary)
    specs, _ = load_specs(sm.SEQUENCE_DIR / f"{vocabulary}.{role}.jsonl")
    check_specs(specs, manifest, role)
    assert specs == generate(manifest, role)
    signers = {default_catalog()[i.video_id].signer_partition for s in specs for i in s.items}
    assert ("test" in signers) == (role == "test")
    pairs = [(a, b) for s in specs for a, b in zip(s.items, s.items[1:], strict=False)]
    assert any(a.label_id == b.label_id for a, b in pairs)
    assert any(i.hold_ms for s in specs for i in s.items)
    assert any(i.dropout_ms for s in specs for i in s.items)


def test_check_specs_rejects_foreign_clip() -> None:
    manifest = load_manifest("evaluation-subset")
    specs = generate(manifest, "val", count=2)
    row: ManifestRow = manifest.rows("test")[0]
    assert row.label_id is not None
    stolen = dataclasses.replace(
        specs[0].items[0], video_id=row.video_id, sha256=row.sha256, label_id=row.label_id
    )
    bad = dataclasses.replace(specs[0], items=(stolen, *specs[0].items[1:]))
    with pytest.raises(DataError, match="không thuộc role"):
        check_specs([bad], manifest, "val")
    with pytest.raises(DataError, match="không thuộc"):
        check_specs(specs, manifest, "test")


def test_unknown_pool_cannot_be_composed() -> None:
    with pytest.raises(DataError):
        generate(load_manifest("evaluation-subset"), "unknown_val")


# --- ghép ----------------------------------------------------------------------------------


def test_active_range_trims_rest() -> None:
    clip = _clip(_spec((2, 0, 0)).items[0])
    start, stop = active_range(clip)
    assert abs(int(clip.t_ms[start]) - 300) <= 70
    assert abs(int(clip.t_ms[-1] - clip.t_ms[stop]) - 300) <= 120


def test_compose_is_deterministic_and_continuous() -> None:
    spec = _spec((1, 0, 0), (2, 300, 0), (2, 0, 200))
    left, right = compose(spec, _clip), compose(spec, _clip)
    np.testing.assert_array_equal(left.arrays.points, right.arrays.points)
    assert np.diff(left.arrays.t_ms).max() <= 60
    assert [w.label_id for w in left.words] == [1, 2, 2]
    for before, after in zip(left.words, left.words[1:], strict=False):
        assert after.start_ms - before.end_ms >= 900
    width = np.ptp(left.arrays.points[:, [11, 12], 0], axis=1) * left.arrays.width
    np.testing.assert_allclose(width, 200, atol=6)


def test_injected_hold_and_dropout() -> None:
    plain = compose(_spec((2, 0, 0)), _clip)
    held = compose(_spec((2, 300, 0)), _clip)
    grown = held.words[0].end_ms - plain.words[0].end_ms
    assert abs(grown - 300) <= 33
    masked = compose(_spec((2, 0, 200)), _clip)
    word = masked.words[0]
    inside = (masked.arrays.t_ms >= word.start_ms) & (masked.arrays.t_ms <= word.end_ms)
    hidden = ~masked.arrays.mask[inside, 16]
    assert 4 <= hidden.sum() <= 8
    assert masked.arrays.mask[:, 11].all()
    assert (masked.arrays.points[~masked.arrays.mask] == 0).all()


def test_segmenter_recovers_composed_words() -> None:
    examples = [
        compose(_spec((1, 0, 0), (2, 300, 0), (2, 0, 200), (3, 0, 0)), _clip),
        compose(_spec((4, 200, 100), (5, 0, 0)), _clip),
    ]
    report = ev.evaluate(examples, CONFIG)["segmentation"]
    assert report["truth"] == report["predicted"] == 6
    assert report["boundary_f1"] == 1.0
    assert (report["over"], report["under"], report["false_emissions"]) == (0, 0, 0)


# --- chấm và dò ----------------------------------------------------------------------------


class _Recognizer:
    manifest: Any = None

    def __init__(self, answers: list[tuple[SegmentStatus, int]]) -> None:
        self._answers = iter(answers)

    def predict(self, sequence: KeypointArrays, top_k: int = 3) -> Prediction:
        status, label = next(self._answers)
        if status is SegmentStatus.INVALID_INPUT:
            return Prediction(status, ())
        top = Candidate(label_id=label, label_vi="x", score=1.0, data_tier="core_si447")
        return Prediction(status, (top,))


def test_wer_counts_uncertain_and_invalid() -> None:
    example = compose(_spec((1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)), _clip)
    answers = [
        (SegmentStatus.ACCEPTED, 1),
        (SegmentStatus.UNCERTAIN, 2),
        (SegmentStatus.INVALID_INPUT, 0),
        (SegmentStatus.ACCEPTED, 4),
    ]
    report = ev.evaluate([example], CONFIG, _Recognizer(answers))["wer_synthetic"]
    assert (report["substitutions"], report["insertions"], report["deletions"]) == (1, 0, 1)
    assert report["reference"] == 4 and report["wer"] == 0.5


def test_no_wer_without_sign_labels() -> None:
    example = compose(_spec((1, 0, 0)), _clip)
    unlabelled = dataclasses.replace(example, words=(Word(0, 100),))
    with pytest.raises(DataError, match="WER"):
        ev.evaluate([unlabelled], CONFIG, _Recognizer([(SegmentStatus.ACCEPTED, 1)] * 9))


def test_tune_prefers_config_that_keeps_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script().hold(600)
    start = script.now
    script.move(DOWN + np.array([0.2, -1.3]), 300).wave(600).hold(620).wave(600)
    script.move(DOWN, 300)
    words = (Word(start, script.now),)
    example = Example("x", script.hold(1200).build(), words)
    monkeypatch.setattr(tn, "START_SPEED", (0.6,))
    monkeypatch.setattr(tn, "STOP_RATIO", (0.5,))
    monkeypatch.setattr(tn, "MIN_ACTIVE_MS", (300,))
    results = tn.tune([example])
    assert [r["config"]["min_pause_ms"] for r in results][:2] == [650, 800]
    assert results[0]["config"]["source"] == "validation"
    assert results[0]["segmentation"]["over"] == 0 < results[-1]["segmentation"]["over"]


def test_grid_is_valid_and_unique() -> None:
    configs = list(tn.grid())
    assert len(set(configs)) == len(configs) == 144


def _fake_keypoints(calls: list[str]) -> Any:
    """Đứng thay signora.keypoints: cache là tệp đánh dấu, dữ liệu là clip tổng hợp."""

    class Cached:
        def arrays(self) -> KeypointArrays:
            return _clip(_spec((2, 0, 0)).items[0])

    def read_cache(path: Path, sha256: str) -> Cached:
        assert path.exists() and sha256
        calls.append(path.as_posix())
        return Cached()

    def write_cache(path: Path, video: Any, sha256: str) -> None:
        calls.append("write")
        path.write_text(sha256)

    return types.SimpleNamespace(
        CACHE_SCHEMA="schema",
        read_cache=read_cache,
        write_cache=write_cache,
        load_model=lambda path: b"",
        extract_video=lambda path, model: None,
    )


def test_tune_command_reads_only_val(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    fake = _fake_keypoints(calls)
    monkeypatch.setattr(ev, "_keypoints", lambda: fake)
    specs, digest = load_specs(sm.SEQUENCE_DIR / "app-demo.val.jsonl")
    for item in {i for s in specs for i in s.items}:
        clip = default_catalog()[item.video_id]
        path = tmp_path / "schema" / clip.signer_partition / f"{item.video_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for name in ("START_SPEED", "STOP_RATIO", "MIN_ACTIVE_MS", "MIN_PAUSE_MS"):
        monkeypatch.setattr(tn, name, getattr(tn, name)[1:2])
    out = tmp_path / "best.json"
    arguments = ["--cache", str(tmp_path), "--vocabulary", "app-demo", "--out", str(out)]
    assert tn.main(arguments) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert (report["role"], report["manifest_sha256"], report["examples"]) == ("val", digest, 60)
    assert not any("/test/" in call for call in calls)
    with pytest.raises(SystemExit):
        tn.main([*arguments, "--role", "test"])
    assert ev.main([*arguments[:4], "--role", "val", "--config", str(out)]) == 0
    assert SegmentationConfig.model_validate(report["config"]).source == "validation"
    capsys.readouterr()


def test_test_sequences_renamed_to_val_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _fake_keypoints([])
    monkeypatch.setattr(ev, "_keypoints", lambda: fake)
    source = (sm.SEQUENCE_DIR / "app-demo.test.jsonl").read_bytes()
    (tmp_path / "app-demo.val.jsonl").write_bytes(source)
    with pytest.raises(DataError, match="không thuộc app-demo/val"):
        ev.load_synthetic("app-demo", "val", tmp_path, tmp_path)


def test_recordings_are_filtered_by_split_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    fake = _fake_keypoints(calls)
    monkeypatch.setattr(ev, "_keypoints", lambda: fake)
    monkeypatch.chdir(tmp_path)
    marks, videos = tmp_path / "mốc.csv", tmp_path / "video"
    videos.mkdir()
    for clip, split in (("a.mp4", "val"), ("b.mp4", "test")):
        (videos / clip).write_bytes(clip.encode())
        info = ClipInfo(clip, "p1", split, split, "an")
        annotation = Annotation(info)
        annotation.add(300, 1700)
        save_annotation(marks, annotation)

    def load() -> tuple[list[Example], str]:
        return ev.load_recordings(marks, "val", videos, tmp_path / "cache", tmp_path / "m")

    examples, digest = load()
    assert [e.example_id for e in examples] == ["a.mp4"]
    assert examples[0].words == (Word(300, 1700),)
    assert digest == hashlib.sha256(marks.read_bytes()).hexdigest()
    load()
    assert calls.count("write") == 1


def test_train_role_supported_for_every_vocabulary() -> None:
    for vocabulary in VOCABULARIES:
        manifest = load_manifest(vocabulary)
        check_specs(generate(manifest, "train", count=3), manifest, "train")

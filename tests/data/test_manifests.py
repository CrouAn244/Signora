import csv
import dataclasses
import hashlib
import json
import unicodedata
from pathlib import Path

import pytest

from ml.data import manifests as mf
from ml.data.guards import (
    LeakageError,
    guard_fit,
    guard_selection,
    learning_data,
    refit_rows,
)
from ml.data.viesign import Catalog, Clip, DataError, display_label, load_source
from signora.contracts.bundle import Vocabulary

CORE = ("lõi_a", "lõi_b")
RARE = "lõi_hiếm"  # thuộc SI447 nhưng không đủ điều kiện tập con


def _clip(video_id: str, label: str, signer: str, row: str, part: str, sha: str = "") -> Clip:
    digest = sha or hashlib.sha256(video_id.encode()).hexdigest()
    return Clip(video_id, f"{video_id}.mp4", digest, label, signer, row, part, "x.csv", "split")


def _catalog() -> dict[str, Clip]:
    clips = []
    for label in CORE:
        for signer in ("1", "2", "3", "4"):
            clips += [
                _clip(f"{label}-{signer}-{i}", label, signer, "train", "train") for i in range(6)
            ]
        clips += [_clip(f"{label}-v{s}", label, s, "val", "val") for s in ("11", "12")]
        clips += [_clip(f"{label}-t{i}", label, "21", "test", "test") for i in range(2)]
    for signer, part in (("1", "train"), ("11", "val"), ("21", "test")):
        clips.append(_clip(f"r-{part}", RARE, signer, part, part))
    # bổ sung: "bạn" có ở train và val, "uống" có ở test, "ai" chỉ của người chưa gán partition
    clips += [
        _clip("s-ban-1", "bạn", "1", "excluded", "train"),
        _clip("s-ban-11", "bạn", "11", "excluded", "val"),
        _clip("s-uong-1", "uống", "1", "excluded", "train"),
        _clip("s-uong-21", "uống", "21", "excluded", "test"),
        _clip("s-ai-99", "ai", "99", "excluded", "unknown"),
    ]
    for i in range(6):
        clips += [
            _clip(f"g{i}-v", f"giao_{i}", "12", "excluded", "val"),
            _clip(f"g{i}-t", f"giao_{i}", "21", "excluded", "test"),
        ]
    clips += [
        _clip("n-tr", "ngoài", "2", "excluded", "train"),
        _clip("n-v", "ngoài", "11", "excluded", "val"),
        _clip("n-u", "ngoài", "99", "excluded", "unknown"),
        _clip("z", "", "", "unknown", "unknown"),
    ]
    return {c.video_id: c for c in clips}


@pytest.fixture
def catalog() -> dict[str, Clip]:
    return _catalog()


def _load(catalog: Catalog, vocabulary: Vocabulary, directory: Path) -> mf.Manifest:
    for name, data in mf.build(catalog).items():
        (directory / name).write_bytes(data)
    return mf.load_manifest(vocabulary, directory)


# --- adapter CSV ---------------------------------------------------------------------------


def _write(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    return path


ALL_HEADER = ["ID_video", "Meaning", "Duration (s)", "split", "Signer", "split_signer_independent"]


def test_all_rows_uses_signer_independent_column(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "ISLR_447_all_rows.csv",
        ALL_HEADER,
        [["A", "x", "1", "train", "1", "test"], ["B", "x", "1", "test", "2", "excluded"]],
    )
    rows = load_source(path)
    assert (rows["A"].row_partition, rows["A"].source_column) == (
        "test",
        "split_signer_independent",
    )
    assert rows["B"].row_partition == "excluded"


def test_all_rows_without_independent_column_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "ISLR_447_all_rows.csv", ALL_HEADER[:5], [["A", "x", "1", "train", "1"]]
    )
    with pytest.raises(DataError, match="split_signer_independent"):
        load_source(path)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([["A", "x", "1", "train", "1"], ["B", "x", "1", "val", "1"]], "signer 1"),
        ([["A", "x", "1", "train", "1"], ["A", "x", "1", "train", "1"]], "trùng ID"),
        ([["A", "x", "1", "excluded", "1"]], "không hợp lệ"),
        ([["A", "x", "1", "train", ""]], "thiếu"),
    ],
)
def test_bad_si447_rows_are_rejected(tmp_path: Path, rows: list[list[str]], message: str) -> None:
    path = _write(tmp_path / "ISLR_447classes_4252videos.csv", ALL_HEADER[:5], rows)
    with pytest.raises(DataError, match=message):
        load_source(path)


def test_unrecognised_csv_never_guesses_split(tmp_path: Path) -> None:
    path = _write(tmp_path / "other.csv", ALL_HEADER[:5], [["A", "x", "1", "train", "1"]])
    with pytest.raises(DataError, match="cột split"):
        load_source(path)


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        ("bệnh_viện", "bệnh viện"),
        ("ti-vi", "ti-vi"),
        ("10_000", "10.000"),
        ("1_000_000", "1.000.000"),
        ("ngày_giải_phóng_miền_nam_30_4", "ngày giải phóng miền nam 30/4"),
        (unicodedata.normalize("NFD", "bệnh_viện"), "bệnh viện"),
    ],
)
def test_display_label(source: str, shown: str) -> None:
    assert display_label(source) == shown


# --- quy tắc manifest ----------------------------------------------------------------------


def test_build_does_not_depend_on_catalog_order(catalog: dict[str, Clip]) -> None:
    backwards = dict(reversed(list(catalog.items())))
    assert mf.build(catalog) == mf.build(backwards)


def test_subset_rule_and_label_ids(catalog: dict[str, Clip], tmp_path: Path) -> None:
    subset = _load(catalog, "evaluation-subset", tmp_path)
    full = _load(catalog, "evaluation-447", tmp_path)
    app = _load(catalog, "app-demo", tmp_path)
    assert [x.source_label for x in subset.labels] == list(CORE)
    assert RARE in {x.source_label for x in full.labels}
    assert app.labels[: len(CORE)] == subset.labels
    assert [x.source_label for x in app.labels[len(CORE) :]] == list(mf.SUPPLEMENTAL_LABELS)


def test_unknown_pools_are_disjoint_and_exclude_known(
    catalog: dict[str, Clip], tmp_path: Path
) -> None:
    for vocabulary in mf.VOCABULARIES:
        manifest = _load(catalog, vocabulary, tmp_path)
        val, test = manifest.rows("unknown_val"), manifest.rows("unknown_test")
        known = {x.source_label for x in manifest.labels}
        assert val and test
        assert not {r.source_label for r in val} & {r.source_label for r in test}
        assert not {r.source_label for r in val + test} & known
        assert {r.partition for r in val} == {"val"} and {r.partition for r in test} == {"test"}
        assert not {"n-tr", "n-u", "z"} & {r.video_id for r in val + test}


def test_supplemental_word_is_unknown_for_evaluation_only(
    catalog: dict[str, Clip], tmp_path: Path
) -> None:
    evaluation = _load(catalog, "evaluation-447", tmp_path)
    app = _load(catalog, "app-demo", tmp_path)
    assert "s-ban-11" in {r.video_id for r in evaluation.rows("unknown_val")}
    assert "s-ban-11" in {r.video_id for r in app.rows("train")}
    assert "s-ban-11" not in {r.video_id for r in app.unknown}


def test_app_partitions(catalog: dict[str, Clip], tmp_path: Path) -> None:
    app = _load(catalog, "app-demo", tmp_path)
    train, val, test = (app.rows(role) for role in mf.ROLES)
    assert {r.partition for r in test} == {"test"}
    assert "s-uong-21" in {r.video_id for r in test}
    assert "s-ai-99" not in {r.video_id for r in app.known}
    assert all(r.partition == "train" or r.data_tier == mf.SUPPLEMENTAL for r in train)
    # signer 11 học "bạn" nên toàn bộ clip lõi của người này rời app-dev, kể cả pool âm
    assert {r.signer for r in val if r.partition == "val"} == {"12"}
    assert not {r.signer for r in train} & {r.signer for r in val + app.rows("unknown_val")}


def test_dev_signers_leave_enough_training_data() -> None:
    clips = [_clip(f"{s}-{i}", "a", s, "train", "train") for s in "12345678" for i in range(2)]
    held = mf.choose_dev_signers(clips, pinned=["1"])
    assert len(held) == 1 and "1" not in held  # 15% của 16 clip chỉ đủ cho một người
    few = [_clip(f"{s}-{i}", "b", s, "train", "train") for s in "12" for i in range(2)]
    assert mf.choose_dev_signers(few, pinned=[]) == []


def test_duplicates_dropped_from_app_but_kept_in_benchmark(
    catalog: dict[str, Clip], tmp_path: Path
) -> None:
    same = catalog["lõi_a-1-0"]
    catalog["lõi_a-1-1"] = dataclasses.replace(catalog["lõi_a-1-1"], sha256=same.sha256)
    clash = catalog["lõi_a-1-2"]
    catalog["lõi_b-1-2"] = dataclasses.replace(catalog["lõi_b-1-2"], sha256=clash.sha256)
    app = {r.video_id for r in _load(catalog, "app-demo", tmp_path).known}
    benchmark = {r.video_id for r in _load(catalog, "evaluation-subset", tmp_path).known}
    assert "lõi_a-1-0" in app
    assert not {"lõi_a-1-1", "lõi_a-1-2", "lõi_b-1-2"} & app
    assert {"lõi_a-1-1", "lõi_a-1-2", "lõi_b-1-2"} <= benchmark


def test_same_take_as_test_never_reaches_learning(
    catalog: dict[str, Clip], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    before = _load(catalog, "evaluation-447", tmp_path / "a")
    victim = next(row for row in before.rows("val"))
    monkeypatch.setattr(mf, "SAME_TAKE_AS_TEST", {victim.video_id: "t"})
    after = _load(catalog, "evaluation-447", tmp_path / "b")
    assert set(before.known) - set(after.known) == {victim}
    assert after.labels == before.labels
    with pytest.raises(LeakageError, match="cùng lần quay"):  # manifest cũ vẫn bị chặn
        learning_data(before, catalog)


def test_tampered_manifest_is_rejected(catalog: dict[str, Clip], tmp_path: Path) -> None:
    _load(catalog, "app-demo", tmp_path)
    path = tmp_path / "app-demo.csv"
    path.write_bytes(path.read_bytes().replace(b",test,", b",train,"))
    with pytest.raises(DataError, match="hash"):
        mf.load_manifest("app-demo", tmp_path)


# --- chốt chặn -----------------------------------------------------------------------------


def _as_train(clip: Clip, tier: str) -> mf.ManifestRow:
    return mf._row(clip, 0, "train", tier)


@pytest.mark.parametrize("vocabulary", mf.VOCABULARIES)
@pytest.mark.parametrize(
    ("video_id", "tier"),
    [
        ("lõi_a-t0", mf.CORE),  # signer test
        ("s-uong-21", mf.SUPPLEMENTAL),  # clip bổ sung của signer test
        ("s-ai-99", mf.SUPPLEMENTAL),  # signer chưa gán
        ("lõi_a-v12", mf.CORE),  # SI447-val lõi
        ("lõi_a-v12", mf.SUPPLEMENTAL),  # SI447-val lõi đội lốt bổ sung
        ("n-tr", mf.CORE),  # clip ngoài SI447 đội lốt lõi
        ("z", mf.CORE),
    ],
)
def test_guard_fit_rejects(
    catalog: dict[str, Clip], vocabulary: Vocabulary, video_id: str, tier: str
) -> None:
    good = _as_train(catalog["lõi_a-1-0"], mf.CORE)
    guard_fit([good], vocabulary, catalog)
    with pytest.raises(LeakageError):
        guard_fit([good, _as_train(catalog[video_id], tier)], vocabulary, catalog)


def test_guard_fit_supplemental_only_for_app(catalog: dict[str, Clip]) -> None:
    row = _as_train(catalog["s-ban-11"], mf.SUPPLEMENTAL)
    guard_fit([row], "app-demo", catalog)
    with pytest.raises(LeakageError):
        guard_fit([row], "evaluation-447", catalog)


def test_guard_does_not_trust_row_columns(catalog: dict[str, Clip]) -> None:
    row = _as_train(catalog["lõi_a-t0"], mf.CORE)
    for forged in (
        dataclasses.replace(row, partition="train"),
        dataclasses.replace(row, partition="train", signer="1"),
        dataclasses.replace(row, video_id="lạ", partition="train"),
    ):
        with pytest.raises(LeakageError):
            guard_fit([forged], "evaluation-447", catalog)


def test_guard_selection_rejects_overlap(catalog: dict[str, Clip], tmp_path: Path) -> None:
    app = _load(catalog, "app-demo", tmp_path)
    fit, val = app.rows("train"), app.rows("val")
    guard_selection(val, app, fit, catalog)
    with pytest.raises(LeakageError, match="signer SI447-test"):
        guard_selection(app.rows("test"), app, fit, catalog)
    with pytest.raises(LeakageError, match="signer có ở cả"):
        guard_selection([dataclasses.replace(fit[0], role="val")], app, fit, catalog)
    with pytest.raises(LeakageError, match="trùng byte"):
        guard_selection(val, app, [dataclasses.replace(fit[0], sha256=val[0].sha256)], catalog)
    with pytest.raises(LeakageError, match="lớp đã biết"):
        guard_selection([dataclasses.replace(val[0], role="unknown_val")], app, [], catalog)


def test_learning_data_never_returns_test(catalog: dict[str, Clip], tmp_path: Path) -> None:
    for vocabulary in mf.VOCABULARIES:
        data = learning_data(_load(catalog, vocabulary, tmp_path), catalog)
        assert "21" not in {r.signer for r in data.train + data.val + data.unknown_val}


def test_refit_never_adds_si447_val(catalog: dict[str, Clip], tmp_path: Path) -> None:
    app = _load(catalog, "app-demo", tmp_path)
    rows = refit_rows(app, catalog)
    assert not {r.video_id for r in rows} & {"lõi_a-v12", "lõi_b-v12"}
    with pytest.raises(LeakageError):
        refit_rows(_load(catalog, "evaluation-447", tmp_path), catalog)


# --- manifest đã commit --------------------------------------------------------------------


@pytest.mark.parametrize("vocabulary", mf.VOCABULARIES)
def test_committed_manifests_pass_guards(vocabulary: Vocabulary) -> None:
    manifest = mf.load_manifest(vocabulary)
    data = learning_data(manifest)
    held_out = manifest.rows("test") + manifest.rows("unknown_test")
    learned = data.train + data.val + data.unknown_val
    for field in ("signer", "sha256", "video_id"):
        left = {getattr(r, field) for r in learned}
        assert not left & {getattr(r, field) for r in held_out}
    summary = json.loads((mf.MANIFEST_DIR / f"{vocabulary}.json").read_text(encoding="utf-8"))
    for role, count in summary["counts"].items():
        rows = manifest.rows(role)
        assert count["clips"] == len(rows)
        assert count["signers"] == len({r.signer for r in rows})

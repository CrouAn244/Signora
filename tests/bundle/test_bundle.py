import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.train.synthetic import make_dataset, make_sequence
from ml.train.synthetic_bundle import (
    ASSET_SHA256,
    EXTRACTOR_VERSION,
    build_synthetic_bundle,
    main,
    synthetic_labels,
    write_samples,
)
from signora.bundle import (
    BundleError,
    bundle_digest,
    load_bundle,
    read_provenance,
    write_bundle,
)
from signora.bundle.scoring import class_scores
from signora.bundle.store import sha256_hex
from signora.bundle.svm import SvmModel
from signora.contracts.bundle import BundleManifest
from signora.contracts.results import SegmentStatus
from signora.contracts.sequence import KeypointSequence, decode_frames
from signora.features import FeatureConfig

CLASSES = 8


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Đường dẫn có dấu: máy thật đặt bundle trong thư mục tiếng Việt.
    path = tmp_path_factory.mktemp("gói") / "nhận diện"
    build_synthetic_bundle(path, classes=CLASSES)
    return path


@pytest.fixture
def copy(source: Path, tmp_path: Path) -> Path:
    target = tmp_path / "bundle"
    target.mkdir()
    for item in source.iterdir():
        (target / item.name).write_bytes(item.read_bytes())
    return target


def edit(path: Path, **changes: Any) -> None:
    data = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    data.update(changes)
    (path / "bundle.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_synthetic_bundle_recognizes_unseen_sequences(source: Path) -> None:
    recognizer = load_bundle(source, expected_role="app_demo")
    sequences, labels = make_dataset(CLASSES, 5, seed=123)
    results = [recognizer.predict(s) for s in sequences]
    hits = [r.top_k[0].label_id == label for r, label in zip(results, labels, strict=True)]
    assert np.mean(hits) > 0.9
    for result in results:
        assert len(result.top_k) == 3
        scores = [c.score for c in result.top_k]
        assert scores == sorted(scores, reverse=True)
        expected = scores[0] >= recognizer.manifest.threshold.accept_score
        assert (result.status is SegmentStatus.ACCEPTED) == expected
    tiers = {c.label_id: c.data_tier for r in results for c in r.top_k}
    assert tiers[CLASSES - 1] == "supplemental_low_data"
    assert tiers[0] == "core_si447"


def test_invalid_sequence_returns_reason_not_exception(source: Path) -> None:
    short = make_sequence(0, np.random.default_rng(0)).slice(0, 3)
    result = load_bundle(source).predict(short)
    assert result.status is SegmentStatus.INVALID_INPUT
    assert result.top_k == ()
    assert result.reason


def test_threshold_makes_result_uncertain_but_keeps_candidates(copy: Path) -> None:
    data = json.loads((copy / "bundle.json").read_text(encoding="utf-8"))
    edit(copy, threshold={**data["threshold"], "accept_score": 1e6})
    result = load_bundle(copy).predict(make_sequence(0, np.random.default_rng(0)), top_k=2)
    assert result.status is SegmentStatus.UNCERTAIN
    assert len(result.top_k) == 2
    assert result.reason


def test_top_k_is_bounded(source: Path) -> None:
    recognizer = load_bundle(source)
    sequence = make_sequence(0, np.random.default_rng(0))
    assert len(recognizer.predict(sequence, top_k=50).top_k) == CLASSES
    with pytest.raises(ValueError):
        recognizer.predict(sequence, top_k=0)


def test_concurrent_predictions_equal_sequential(source: Path) -> None:
    recognizer = load_bundle(source)
    sequences, _ = make_dataset(CLASSES, 4, seed=5)
    expected = [recognizer.predict(s).top_k for s in sequences]
    with ThreadPoolExecutor(8) as pool:
        actual = [r.top_k for r in pool.map(recognizer.predict, sequences)]
    assert actual == expected


def test_modified_weights_are_rejected(copy: Path) -> None:
    data = bytearray((copy / "svm.npz").read_bytes())
    data[len(data) // 2] ^= 1
    (copy / "svm.npz").write_bytes(data)
    with pytest.raises(BundleError, match="sha256"):
        load_bundle(copy)


def test_missing_and_extra_files_are_rejected(copy: Path) -> None:
    (copy / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(BundleError, match="thừa"):
        load_bundle(copy)
    (copy / "notes.txt").unlink()
    (copy / "svm.npz").unlink()
    with pytest.raises(BundleError, match="thiếu"):
        load_bundle(copy)
    with pytest.raises(BundleError, match="không đọc được"):
        load_bundle(copy / "không có")


def test_role_and_trusted_digest_are_enforced(copy: Path) -> None:
    digest = bundle_digest(copy)
    load_bundle(copy, expected_role="app_demo", expected_digest=digest)
    with pytest.raises(BundleError, match="vai trò"):
        load_bundle(copy, expected_role="evaluation")
    edit(copy, bundle_version="other")
    with pytest.raises(BundleError, match="digest"):
        load_bundle(copy, expected_digest=digest)


@pytest.mark.parametrize(
    "changes",
    [
        {"model_role": "evaluation"},
        {"vocabulary": "evaluation-447"},
        {"feature_schema_version": "kp-v2"},
        {"files": {}},
        {"files": {"../svm.npz": "0" * 64}},
        {"model_kind": "gru"},
        {"model_config_json": {}},
    ],
)
def test_inconsistent_manifest_is_rejected(copy: Path, changes: dict[str, Any]) -> None:
    edit(copy, **changes)
    with pytest.raises(BundleError):
        load_bundle(copy)


def test_label_count_must_match_the_model(copy: Path) -> None:
    data = json.loads((copy / "bundle.json").read_text(encoding="utf-8"))
    edit(copy, labels=data["labels"][:-1])
    with pytest.raises(BundleError, match="lớp"):
        load_bundle(copy)


def test_pickled_arrays_are_never_loaded(copy: Path) -> None:
    np.savez(copy / "svm.npz", mean=np.array([{"a": 1}], dtype=object), allow_pickle=True)
    edit(copy, files={"svm.npz": sha256_hex((copy / "svm.npz").read_bytes())})
    with pytest.raises(BundleError):
        load_bundle(copy)


def test_provenance_is_optional_and_covered_by_the_digest(source: Path, tmp_path: Path) -> None:
    assert read_provenance(source) is None  # bundle ghi trước khi có tệp này
    manifest = load_bundle(source).manifest.model_dump(exclude={"files"})
    target, note = tmp_path / "mới", {"reproduce_command": "python -m x --có dấu"}
    write_bundle(target, manifest, (source / "svm.npz").read_bytes(), provenance=note)
    assert sorted(p.name for p in target.iterdir()) == ["bundle.json", "provenance.json", "svm.npz"]
    assert read_provenance(target, bundle_digest(target)) == note
    sequence = make_sequence(0, np.random.default_rng(0))
    old, new = (load_bundle(path).predict(sequence) for path in (source, target))
    assert new.top_k == old.top_k
    (target / "provenance.json").write_text("{}", encoding="utf-8")
    for read in (load_bundle, read_provenance):
        with pytest.raises(BundleError, match="sha256"):
            read(target)


def test_bundle_is_immutable_and_failed_write_leaves_nothing(source: Path, tmp_path: Path) -> None:
    manifest = load_bundle(source).manifest.model_dump(exclude={"files"})
    weights = (source / "svm.npz").read_bytes()
    with pytest.raises(BundleError, match="tồn tại"):
        write_bundle(source, manifest, weights)
    with pytest.raises(BundleError):
        write_bundle(tmp_path / "x" / "new", manifest, weights[:100])
    assert not (tmp_path / "x").exists()
    write_bundle(tmp_path / "x" / "new", manifest, weights)
    assert [p.name for p in (tmp_path / "x").iterdir()] == ["new"]
    assert bundle_digest(tmp_path / "x" / "new") == bundle_digest(source)


@pytest.mark.parametrize("classes", [2, 3, 7])
def test_numpy_svm_equals_scikit_learn(classes: int) -> None:
    decomposition = pytest.importorskip("sklearn.decomposition")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    svm = pytest.importorskip("sklearn.svm")
    rng = np.random.default_rng(classes)
    centers = rng.normal(0, 1.5, (classes, 12))
    y = np.repeat(np.arange(classes), 9)
    x = centers[y] + rng.normal(0, 1.5, (len(y), 12))
    probe = rng.normal(0, 2, (50, 12))
    scaler = preprocessing.StandardScaler().fit(x)
    pca = decomposition.PCA(6).fit(scaler.transform(x))
    svc = svm.SVC(C=2, class_weight="balanced").fit(pca.transform(scaler.transform(x)), y)
    model = SvmModel.from_bytes(SvmModel.from_sklearn(scaler, pca, svc, classes).to_bytes())
    ours = model.logits(probe)
    reference = svc.decision_function(pca.transform(scaler.transform(probe)))
    if classes == 2:
        assert np.array_equal(ours.argmax(1), (reference > 0).astype(int))
        assert ours[:, 1] - ours[:, 0] == pytest.approx(
            np.sign(reference) + 2 * reference / (3 * (np.abs(reference) + 1))
        )
    else:
        assert np.allclose(ours, reference, atol=1e-9)


def test_svm_label_without_training_clips_is_never_predicted() -> None:
    svm = pytest.importorskip("sklearn.svm")
    decomposition = pytest.importorskip("sklearn.decomposition")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    rng = np.random.default_rng(0)
    y = np.repeat([0, 2, 3], 6)
    x = rng.normal(0, 1, (18, 5)) + y[:, None]
    scaler = preprocessing.StandardScaler().fit(x)
    pca = decomposition.PCA(3).fit(scaler.transform(x))
    svc = svm.SVC().fit(pca.transform(scaler.transform(x)), y)
    logits = SvmModel.from_sklearn(scaler, pca, svc, 5).logits(x)
    assert logits.shape == (18, 5)
    assert (logits[:, [1, 4]] == -1).all()
    assert (logits[:, [0, 2, 3]] > -1).all()
    assert np.array_equal(logits.argmax(1), svc.predict(pca.transform(scaler.transform(x))))


def test_score_rules() -> None:
    logits = np.array([[1.0, 3.0, 2.5], [1000.0, 0.0, 0.0]])
    margin = class_scores(logits, "margin")
    assert margin.tolist() == [[-2.0, 0.5, -0.5], [1000.0, -1000.0, -1000.0]]
    softmax = class_scores(logits, "max_softmax")
    assert softmax.sum(axis=1) == pytest.approx([1, 1])
    assert softmax[0] == pytest.approx(np.exp(logits[0]) / np.exp(logits[0]).sum())
    assert softmax[1, 0] == pytest.approx(1)


@pytest.mark.parametrize(
    ("kind", "model"),
    [
        ("gru", {"width": 16, "layers": 1, "dropout": 0.1}),
        ("tcn", {"width": 16, "layers": 2, "dropout": 0.1}),
        ("stgcn", {"width": 8, "layers": 2, "dropout": 0.1}),
    ],
)
def test_network_bundle_round_trip(tmp_path: Path, kind: str, model: dict[str, float]) -> None:
    torch = pytest.importorskip("torch")
    import io

    from signora.bundle.networks import build_network
    from signora.features import channel_count, network_channels, prepare

    torch.manual_seed(0)
    config = FeatureConfig()
    network = build_network(kind, channel_count(config), CLASSES, model).eval()
    buffer = io.BytesIO()
    torch.save(network.state_dict(), buffer)
    synthetic = {
        "bundle_version": f"net-{kind}",
        "model_role": "evaluation",
        "vocabulary": "evaluation-subset",
        "vocabulary_version": "v",
        "model_kind": kind,
        "model_config_json": {
            **config.to_json(),
            **{f"model.{k}": v for k, v in model.items()},
        },
        "extractor_version": EXTRACTOR_VERSION,
        "extractor_asset_sha256": ASSET_SHA256,
        "training_manifest_hash": "h",
        "labels": synthetic_labels("evaluation-subset", CLASSES),
        "threshold": {
            "accept_score": 0.0,
            "score_rule": "max_softmax",
            "source": "heuristic",
            "note": "",
        },
        "segmentation": {},
        "seed": 0,
        "code_sha": "c",
    }
    out = tmp_path / kind
    manifest = write_bundle(out, synthetic, buffer.getvalue())
    assert isinstance(manifest, BundleManifest)
    sequence = make_sequence(1, np.random.default_rng(0))
    result = load_bundle(out).predict(sequence, top_k=CLASSES)
    p = prepare(sequence, config)
    x = torch.from_numpy(network_channels(p.points, p.mask, p.dt_s, config)[None])
    with torch.inference_mode():
        expected = torch.softmax(network(x)[0].double(), 0).numpy()
    got = {c.label_id: c.score for c in result.top_k}
    assert [got[i] for i in range(CLASSES)] == pytest.approx(expected.tolist(), abs=1e-6)

    broken = network.state_dict()
    broken.pop(next(iter(broken)))
    buffer = io.BytesIO()
    torch.save(broken, buffer)
    with pytest.raises(BundleError):
        write_bundle(tmp_path / "bad", synthetic, buffer.getvalue())


def test_cli_and_samples_agree(tmp_path: Path) -> None:
    out, samples = tmp_path / "b", tmp_path / "s.json"
    assert main(["--out", str(out), "--classes", "4", "--samples", str(samples)]) == 0
    recognizer = load_bundle(out)
    for item in json.loads(samples.read_text(encoding="utf-8")):
        body = KeypointSequence.model_validate(item["sequence"])
        assert body.extractor_version == recognizer.manifest.extractor_version
        result = recognizer.predict(decode_frames(body.frames, body.width, body.height))
        assert result.top_k[0].label_vi == item["label_vi"]


def test_synthetic_extractor_constants_match_the_keypoint_package() -> None:
    keypoints = pytest.importorskip("signora.keypoints")
    if not hasattr(keypoints, "EXTRACTOR_VERSION"):
        pytest.skip("signora.keypoints chưa có mã trên nhánh này")
    assert keypoints.EXTRACTOR_VERSION == EXTRACTOR_VERSION
    assert keypoints.ASSET_SHA256 == ASSET_SHA256


def test_samples_are_deterministic(tmp_path: Path) -> None:
    write_samples(tmp_path / "a.json", 3)
    write_samples(tmp_path / "b.json", 3)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()

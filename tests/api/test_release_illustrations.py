"""Ghim snapshot ảnh minh hoạ trong release: tạo manifest, deploy và lui bản với Docker giả."""

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.release_manifest import ReleaseManifest, main
from tests.api.release_support import Machine, create, make_bundle, windows


def png(tag: str) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + tag.encode()


def make_snapshot(root: Path, version: str, *tags: str) -> Path:
    """Snapshot tổng hợp đúng bố cục của signora.retrieval.snapshot.write_snapshot."""
    folder = root / "snapshots" / version
    (folder / "images").mkdir(parents=True)
    steps = []
    for index, tag in enumerate(tags, 1):
        digest = sha256(png(tag)).hexdigest()
        (folder / "images" / f"{digest}.png").write_bytes(png(tag))
        steps.append(
            {
                "step_index": index,
                "image_sha256": digest,
                "image_type": "png",
                "description_vi": f"Bước {index}",
            }
        )
    item = {"entry_id": "A0001", "source_sha256": "b" * 64, "set_version": "v1", "steps": steps}
    body = {"snapshot_version": version, "sets": [item]}
    (folder / "snapshot.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    if not (root / "revoked.json").exists():
        revoke(root)
    return folder


def revoke(root: Path, *set_ids: str) -> None:
    (root / "revoked.json").write_text(json.dumps({"set_ids": set_ids}), encoding="utf-8")


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return make_bundle(tmp_path / "bundle")


def create_with(bundle: Path, out: Path, snapshot: Path) -> int:
    return create(bundle, out, "--illustrations", str(snapshot))


def test_create_pins_snapshot_and_old_manifest_stays_valid(bundle: Path, tmp_path: Path) -> None:
    snapshot, out = make_snapshot(tmp_path / "anh", "snap-1", "a", "b"), tmp_path / "v1.json"
    assert create_with(bundle, out, snapshot) == 0
    pin = ReleaseManifest.model_validate_json(out.read_bytes()).illustrations
    assert pin is not None and pin.snapshot_version == "snap-1"
    assert pin.snapshot_sha256 == sha256((snapshot / "snapshot.json").read_bytes()).hexdigest()
    old = json.loads(out.read_text(encoding="utf-8"))
    del old["illustrations"]
    assert ReleaseManifest.model_validate(old).illustrations is None
    old["illustrations"] = {"snapshot_version": "../ngoai", "snapshot_sha256": "0" * 64}
    out.write_text(json.dumps(old), encoding="utf-8")
    assert main(["validate", str(out)]) == 1


def spoil_image(folder: Path) -> None:
    next((folder / "images").iterdir()).write_bytes(png("khac"))


def drop_image(folder: Path) -> None:
    next((folder / "images").iterdir()).unlink()


def add_image(folder: Path) -> None:
    (folder / "images" / "la.png").write_bytes(png("la"))


SPOILS = [spoil_image, drop_image, add_image]


@pytest.mark.parametrize("spoil", SPOILS)
def test_create_refuses_damaged_snapshot(
    spoil: Callable[[Path], None], bundle: Path, tmp_path: Path
) -> None:
    snapshot, out = make_snapshot(tmp_path / "anh", "snap-1", "a", "b"), tmp_path / "v1.json"
    spoil(snapshot)
    assert create_with(bundle, out, snapshot) == 1 and not out.exists()


def test_create_refuses_renamed_or_empty_snapshot(bundle: Path, tmp_path: Path) -> None:
    snapshot, out = make_snapshot(tmp_path / "anh", "snap-1", "a"), tmp_path / "v1.json"
    assert create_with(bundle, out, snapshot.rename(snapshot.with_name("snap-2"))) == 1
    assert create_with(bundle, out, make_snapshot(tmp_path / "anh", "snap-3")) == 1


@pytest.fixture
def machine(tmp_path: Path, bundle: Path) -> Machine:
    return Machine(tmp_path, bundle)


@windows
def test_rollback_restores_snapshot_but_never_revoked_sets(machine: Machine) -> None:
    make_snapshot(machine.published, "snap-1", "a", "b")
    make_snapshot(machine.published, "snap-2", "c")
    assert machine.deploy(machine.manifest("v1.0.0", "snap-1")) == 0, machine.output
    assert machine.pinned() == "snap-1" and machine.revoked() == []
    expected = f"SIGNORA_ILLUSTRATION_HOST_DIR='{machine.store.as_posix()}'"
    assert expected in machine.release_env("v1.0.0")

    # Phân biệt hoa thường: hai mã bộ khác nhau không được gộp làm một.
    revoke(machine.published, "A0001/v1", "a0001/v1")
    assert machine.deploy(machine.manifest("v2.0.0", "snap-2")) == 0, machine.output
    assert machine.pinned() == "snap-2"
    assert sorted(machine.revoked()) == ["A0001/v1", "a0001/v1"]

    revoke(machine.published, "B0001/v1")
    assert machine.run("rollback.ps1") == 0, machine.output
    assert machine.pinned() == "snap-1"
    assert sorted(machine.revoked()) == ["A0001/v1", "B0001/v1", "a0001/v1"]


@windows
@pytest.mark.parametrize(
    "fault",
    [{"FAKE_BROKEN": "v2.0.0"}, {"FAKE_SERVED": "snap-1"}],
    ids=["api_down", "wrong_images"],
)
def test_failed_deploy_returns_to_previous_snapshot(
    fault: dict[str, str], machine: Machine
) -> None:
    make_snapshot(machine.published, "snap-1", "a")
    make_snapshot(machine.published, "snap-2", "b")
    assert machine.deploy(machine.manifest("v1.0.0", "snap-1")) == 0, machine.output
    assert machine.deploy(machine.manifest("v2.0.0", "snap-2"), **fault) == 1, machine.output
    assert machine.pinned() == "snap-1"
    assert machine.pointers()[0] == "v1.0.0"


@windows
@pytest.mark.parametrize("spoil", [*SPOILS, lambda folder: (folder / "snapshot.json").unlink()])
def test_deploy_refuses_damaged_snapshot_before_touching_docker(
    spoil: Callable[[Path], None], machine: Machine
) -> None:
    folder = make_snapshot(machine.published, "snap-1", "a", "b")
    manifest = machine.manifest("v1.0.0", "snap-1")
    spoil(folder)
    assert machine.deploy(manifest) == 2, machine.output
    assert not machine.log.exists() and not (machine.store / "pin.json").exists()


@windows
def test_republished_version_with_other_content_is_refused(machine: Machine) -> None:
    folder = make_snapshot(machine.published, "snap-1", "a")
    assert machine.deploy(machine.manifest("v1.0.0", "snap-1")) == 0, machine.output
    folder.rename(machine.tmp / "cu")
    make_snapshot(machine.published, "snap-1", "khac")
    assert machine.deploy(machine.manifest("v2.0.0", "snap-1")) == 2, machine.output
    assert machine.pinned() == "snap-1"


@windows
@pytest.mark.parametrize("content", [None, "{}", '{"set_ids": "A0001/v1"}', "hong"])
def test_unreadable_revocations_stop_deploy_and_rollback(
    content: str | None, machine: Machine
) -> None:
    make_snapshot(machine.published, "snap-1", "a")
    make_snapshot(machine.published, "snap-2", "b")
    assert machine.deploy(machine.manifest("v1.0.0", "snap-1")) == 0, machine.output
    assert machine.deploy(machine.manifest("v2.0.0", "snap-2")) == 0, machine.output
    path = machine.published / "revoked.json"
    path.unlink() if content is None else path.write_text(content, encoding="utf-8")
    assert machine.run("rollback.ps1") == 2, machine.output
    assert machine.deploy(machine.manifest("v3.0.0", "snap-1")) == 2, machine.output
    assert machine.pinned() == "snap-2"


@windows
def test_release_without_illustrations_keeps_configured_folder(machine: Machine) -> None:
    make_snapshot(machine.published, "snap-1", "a")
    old = json.loads(machine.manifest("v1.0.0").read_text(encoding="utf-8"))
    del old["illustrations"]
    path = machine.tmp / "cu.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    assert machine.deploy(path) == 0, machine.output
    assert "ILLUSTRATION" not in machine.release_env("v1.0.0")
    assert not machine.store.exists()
    assert machine.deploy(machine.manifest("v2.0.0", "snap-1")) == 0, machine.output
    assert machine.run("rollback.ps1") == 0, machine.output


@windows
def test_store_is_readable_by_api_code(machine: Machine) -> None:
    """Khoá định dạng với phần đọc ảnh của API."""
    snapshot = pytest.importorskip("signora.retrieval.snapshot")
    image = png("that")
    digest = sha256(image).hexdigest()
    step = snapshot.SnapshotStep(
        step_index=1, image_sha256=digest, image_type="png", description_vi="Đưa tay lên"
    )
    item = snapshot.SnapshotSet(
        entry_id="A0001", source_sha256="b" * 64, set_version="v1", steps=[step]
    )
    body = snapshot.Snapshot(snapshot_version="snap-1", sets=[item])
    pin = snapshot.write_snapshot(machine.published, body, {digest: image})
    snapshot.revoke_sets(machine.published, ["A0001/v1"])
    manifest = machine.manifest("v1.0.0", "snap-1")
    pinned = ReleaseManifest.model_validate_json(manifest.read_bytes()).illustrations
    assert pinned is not None and pinned.model_dump() == pin.model_dump()
    assert machine.deploy(manifest) == 0, machine.output
    active, images, revoked = snapshot.read_active(machine.store)
    assert active == body and revoked == {"A0001/v1"}
    assert (images / f"{digest}.png").read_bytes() == image

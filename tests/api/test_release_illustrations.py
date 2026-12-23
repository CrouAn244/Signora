"""Ghim snapshot ảnh minh hoạ trong release: tạo manifest, deploy và lui bản với Docker giả."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from scripts.release_manifest import ReleaseManifest, main
from tests.api.support import make_manifest

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
IMAGE = "signora-api:v1@sha256:" + "0" * 64
windows = pytest.mark.skipif(sys.platform != "win32", reason="cần Windows PowerShell")

# Đứng ở PATH thay docker, đủ câu trả lời cho deploy.ps1. Như API thật, đọc pin.json lúc được hỏi.
FAKE_DOCKER = f"""
import json, os, pathlib, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
if "SIGNORA_ILLUSTRATION_HOST_DIR" in os.environ:
    sys.exit("biến của shell sẽ thắng release.env")
if args[:2] == ["image", "inspect"]:
    labels = {{"org.opencontainers.image.revision": "{SHA}"}}
    image = {{"Id": "sha256:" + "0" * 64, "RepoDigests": [], "Config": {{"Labels": labels}}}}
    print(json.dumps([image]))
elif args[-1] in ("current", "head"):
    print(1)
elif args[-1] == "api" and "up" in args and os.environ.get("FAKE_BROKEN", "?") in " ".join(args):
    sys.exit(1)
elif "-c" in args and "exec" in args:
    root = pathlib.Path(os.environ["FAKE_STORE"])
    pin = json.loads((root / "pin.json").read_text())
    print(os.environ.get("FAKE_SERVED") or pin["snapshot_version"])
"""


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
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "weights.npz").write_bytes(b"gia lap")
    manifest = make_manifest(files={"weights.npz": sha256(b"gia lap").hexdigest()})
    (folder / "bundle.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    return folder


def create(bundle: Path, out: Path, snapshot: Path | None, version: str = "v1.0.0") -> int:
    arguments = ["create", "--version", version, "--image", IMAGE, "--source-sha", SHA]
    extra = ["--illustrations", str(snapshot)] if snapshot else []
    return main([*arguments, "--bundle", str(bundle), "--out", str(out), *extra])


def test_create_pins_snapshot_and_old_manifest_stays_valid(bundle: Path, tmp_path: Path) -> None:
    snapshot, out = make_snapshot(tmp_path / "anh", "snap-1", "a", "b"), tmp_path / "v1.json"
    assert create(bundle, out, snapshot) == 0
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
    assert create(bundle, out, snapshot) == 1 and not out.exists()


def test_create_refuses_renamed_or_empty_snapshot(bundle: Path, tmp_path: Path) -> None:
    snapshot, out = make_snapshot(tmp_path / "anh", "snap-1", "a"), tmp_path / "v1.json"
    assert create(bundle, out, snapshot.rename(snapshot.with_name("snap-2"))) == 1
    assert create(bundle, out, make_snapshot(tmp_path / "anh", "snap-3")) == 1


class Machine:
    """Thư mục trạng thái, gốc phát hành ảnh và Docker giả của một máy."""

    def __init__(self, tmp_path: Path, bundle: Path) -> None:
        self.tmp, self.bundle = tmp_path, bundle
        self.state, self.published = tmp_path / "trạng thái", tmp_path / "ảnh đã duyệt"
        self.store, self.log = self.state / "illustrations", tmp_path / "docker.log"
        self.state.mkdir()
        self.published.mkdir()
        (self.state / "compose.env").write_text(
            f"X=1\nSIGNORA_ILLUSTRATION_HOST_DIR='{self.published.as_posix()}'\n", encoding="utf-8"
        )
        fake = tmp_path / "bin"
        fake.mkdir()
        (fake / "fake.py").write_text(FAKE_DOCKER, encoding="utf-8")
        (fake / "docker.cmd").write_text(
            f'@"{sys.executable}" -I "%~dp0fake.py" %*\n', encoding="utf-8"
        )
        # Như khi bị gọi gián tiếp từ PowerShell 7: module của bản 7 đứng trước, khai đủ lệnh mà 5.1
        # không nạp được. Cmdlet vẫn chạy nhưng hàm như Get-FileHash thì mất.
        module = tmp_path / "ps7" / "Microsoft.PowerShell.Utility"
        module.mkdir(parents=True)
        used = "Compare-Object ConvertFrom-Json ConvertTo-Json Get-Date Get-FileHash New-Object"
        used += " Sort-Object Write-Host"
        (module / f"{module.name}.psd1").write_text(
            "@{ ModuleVersion='7.0.0.0'; GUID='1DA87E53-152B-403E-98DC-74D7B4D63D59'\n"
            "CompatiblePSEditions=@('Core'); PowerShellVersion='3.0'; FunctionsToExport=@()\n"
            f"CmdletsToExport=@({','.join(repr(name) for name in used.split())})\n"
            "NestedModules='Microsoft.PowerShell.Commands.Utility.dll' }",
            encoding="utf-8",
        )
        system = Path(os.environ.get("SYSTEMROOT", "")) / "System32/WindowsPowerShell/v1.0/Modules"
        self.env = {
            **os.environ,
            "PSMODULEPATH": f"{module.parent}{os.pathsep}{system}",
            "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
            "FAKE_STORE": str(self.store),
            # Biến còn sót trong shell không được thắng release.env.
            "SIGNORA_ILLUSTRATION_HOST_DIR": "D:/khong-dung",
        }

    def manifest(self, version: str, snapshot: str | None) -> Path:
        path = self.tmp / f"{version}.json"
        folder = self.published / "snapshots" / snapshot if snapshot else None
        assert create(self.bundle, path, folder, version) == 0
        return path

    def run(self, script: str, *arguments: str, **env: str) -> int:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        done = subprocess.run(
            [*command, str(ROOT / "scripts" / script), "-StateDir", str(self.state), *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env={**self.env, **env},
        )
        self.output = done.stdout + done.stderr
        return done.returncode

    def deploy(self, manifest: Path, **env: str) -> int:
        arguments = ("-Manifest", str(manifest), "-BundleDir", str(self.bundle))
        return self.run("deploy.ps1", *arguments, **env)

    def pinned(self) -> str:
        pin: dict[str, Any] = json.loads((self.store / "pin.json").read_text(encoding="utf-8"))
        body = (self.store / "snapshots" / pin["snapshot_version"] / "snapshot.json").read_bytes()
        assert pin["snapshot_sha256"] == sha256(body).hexdigest()
        return str(pin["snapshot_version"])

    def revoked(self) -> list[str]:
        content = json.loads((self.store / "revoked.json").read_text(encoding="utf-8"))
        ids: list[str] = content["set_ids"]
        return ids

    def release_env(self, version: str) -> str:
        return (self.state / "releases" / version / "release.env").read_text(encoding="utf-8")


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
    assert (machine.state / "current.txt").read_text(encoding="utf-8") == "v1.0.0"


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
    old = json.loads(machine.manifest("v1.0.0", None).read_text(encoding="utf-8"))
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

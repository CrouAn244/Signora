"""Release tổng hợp và máy deploy giả: bundle, client .zip, Docker giả đứng ở PATH."""

import json
import os
import subprocess
import sys
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from scripts.release_manifest import main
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
    if "FAKE_NO_IMAGE" in os.environ:
        sys.exit("Error: No such image")
    revision = os.environ.get("FAKE_REVISION", "{SHA}")
    labels = {{"org.opencontainers.image.revision": revision}}
    image = {{"Id": "sha256:" + "0" * 64, "RepoDigests": [], "Config": {{"Labels": labels}}}}
    print(json.dumps([image]))
elif args[0] == "pull":
    sys.exit("Error: manifest unknown")
elif args[-1] in ("current", "head"):
    print(1)
elif args[-1] == "api" and "up" in args and os.environ.get("FAKE_BROKEN", "?") in " ".join(args):
    sys.exit(1)
elif "logs" in args:
    if "FAKE_NO_LOGS" in os.environ:
        sys.exit("daemon hỏng")
    release = next(p for p in args if p.endswith("release.env"))
    version = pathlib.Path(release).parent.name
    sys.stdout.buffer.write(f"{{version}}: không nạp được bundle\\n".encode())
elif "-c" in args and "exec" in args:
    root = pathlib.Path(os.environ["FAKE_STORE"])
    pin = json.loads((root / "pin.json").read_text())
    print(os.environ.get("FAKE_SERVED") or pin["snapshot_version"])
"""


def make_bundle(folder: Path) -> Path:
    folder.mkdir()
    (folder / "weights.npz").write_bytes(b"gia lap")
    manifest = make_manifest(files={"weights.npz": sha256(b"gia lap").hexdigest()})
    (folder / "bundle.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    return folder


def create(bundle: Path, out: Path, *extra: str, version: str = "v1.0.0") -> int:
    arguments = ["create", "--version", version, "--image", IMAGE, "--source-sha", SHA]
    return main([*arguments, "--bundle", str(bundle), "--out", str(out), *extra])


def make_client(path: Path, source_sha: str = SHA, **changes: bytes | None) -> Path:
    """Client .zip đúng bố cục của build_exe.ps1. changes: nội dung từng tệp, None là bỏ."""
    info = json.dumps({"build_id": "b1", "source_sha": source_sha}).encode()
    names = {
        "exe": "Signora.exe",
        "info": "_internal/assets/build-info.json",
        "extra": "_internal/thêm.txt",
        "sums": "SHA256SUMS",
    }
    files = {"exe": b"MZ gia lap", "info": info}
    kept = {key: data for key, data in files.items() if changes.get(key, data) is not None}
    lines = [f"{sha256(data).hexdigest()}  {names[key]}" for key, data in kept.items()]
    written = {**files, "sums": "\r\n".join(lines).encode(), **changes}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, data in written.items():
            if data is not None:
                archive.writestr(f"Signora/{names[key]}", data)
    return path


def powershell7_modules(tmp_path: Path) -> dict[str, str]:
    """PSModulePath như khi Windows PowerShell 5.1 bị gọi gián tiếp từ PowerShell 7.

    Module của bản 7 đứng trước, khai đủ lệnh mà 5.1 không nạp được: cmdlet vẫn chạy nhưng hàm như
    Get-FileHash thì mất."""
    module = tmp_path / "ps7" / "Microsoft.PowerShell.Utility"
    module.mkdir(parents=True)
    used = "Add-Type Compare-Object ConvertFrom-Json ConvertTo-Json Get-Date Get-FileHash"
    used += " Measure-Object New-Object Sort-Object Write-Host"
    (module / f"{module.name}.psd1").write_text(
        "@{ ModuleVersion='7.0.0.0'; GUID='1DA87E53-152B-403E-98DC-74D7B4D63D59'\n"
        "CompatiblePSEditions=@('Core'); PowerShellVersion='3.0'; FunctionsToExport=@()\n"
        f"CmdletsToExport=@({','.join(repr(name) for name in used.split())})\n"
        "NestedModules='Microsoft.PowerShell.Commands.Utility.dll' }",
        encoding="utf-8",
    )
    system = Path(os.environ.get("SYSTEMROOT", "")) / "System32/WindowsPowerShell/v1.0/Modules"
    return {"PSMODULEPATH": f"{module.parent}{os.pathsep}{system}"}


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
        self.env = {
            **os.environ,
            **powershell7_modules(tmp_path),
            "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
            "FAKE_STORE": str(self.store),
            # Biến còn sót trong shell không được thắng release.env.
            "SIGNORA_ILLUSTRATION_HOST_DIR": "D:/khong-dung",
        }

    def manifest(self, version: str, snapshot: str | None = None, *extra: str) -> Path:
        path = self.tmp / f"{version}.json"
        if snapshot:
            extra += ("--illustrations", str(self.published / "snapshots" / snapshot))
        assert create(self.bundle, path, *extra, version=version) == 0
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

    def deploy(self, manifest: Path, *extra: str, **env: str) -> int:
        arguments = ("-Manifest", str(manifest), "-BundleDir", str(self.bundle), *extra)
        return self.run("deploy.ps1", *arguments, **env)

    def docker_calls(self) -> list[list[str]]:
        lines = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        return [json.loads(line) for line in lines]

    def pointers(self) -> tuple[str, ...]:
        """(bản đang chạy, bản trước) mà deploy và rollback ghi lại."""
        paths = [self.state / f"{name}.txt" for name in ("current", "previous")]
        return tuple(p.read_text(encoding="utf-8") if p.exists() else "" for p in paths)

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

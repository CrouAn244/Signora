"""Release manifest (releases/<phiên bản>.json): ghim mã, image API, bundle, client, ảnh minh hoạ.

create --version v1.0.0 --image ghcr.io/...@sha256:... --bundle <thư mục>
    [--client app.zip] [--illustrations <gốc>/snapshots/<phiên bản>] --out f
client <app.zip> --source-sha <sha>    kiểm tệp .zip do scripts/build_exe.ps1 xuất
validate <tệp>      schema (in JSON Schema, bản lưu ở infra/release.schema.json)
"""

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from signora.contracts.bundle import BundleManifest
from signora.contracts.results import CLIENT_VERSION, ModelRole

# Bố cục .zip do scripts/build_exe.ps1 xuất; release_common.ps1 (Assert-Client) đọc cùng chỗ.
CLIENT_ROOT = "Signora/"
CLIENT_EXE = "Signora.exe"
CLIENT_INFO = "_internal/assets/build-info.json"
CLIENT_SUMS = "SHA256SUMS"

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ApiImage(_Strict):
    reference: str = Field(pattern=r"^[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._-]+)?$")
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class BundlePin(_Strict):
    bundle_version: str = Field(pattern=r"^[A-Za-z0-9._-]{1,80}$")
    digest: Sha256  # sha256 của bundle.json; tệp đó ghim sha256 mọi tệp còn lại
    model_role: ModelRole
    feature_schema_version: Literal["kp-v1"]
    extractor_version: str = Field(pattern=r"^[A-Za-z0-9._-]{1,128}$")
    extractor_asset_sha256: Sha256
    training_manifest_hash: str


class ClientPin(_Strict):
    archive: str = Field(pattern=r"^[A-Za-z0-9._-]+\.zip$")
    sha256: Sha256
    client_version: str


class IllustrationPin(_Strict):
    """Cùng hai trường với pin.json của signora.retrieval.snapshot."""

    snapshot_version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    snapshot_sha256: Sha256  # sha256 của snapshot.json; tệp đó ghim sha256 mọi ảnh


class ReleaseManifest(_Strict):
    format_version: Literal["release-v1"] = "release-v1"
    release_version: str = Field(pattern=r"^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$")
    created_at: datetime
    source_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    api_image: ApiImage
    bundle: BundlePin
    client: ClientPin | None = None  # None khi chưa phát hành kèm app
    # None khi release không quản lý ảnh: API dùng thư mục ảnh ghi trong compose.env.
    illustrations: IllustrationPin | None = None


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin_bundle(folder: Path) -> BundlePin:
    raw = (folder / "bundle.json").read_bytes()
    manifest = BundleManifest.model_validate_json(raw)
    for name, digest in manifest.files.items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"bundle hỏng: sai sha256 {name}")
    return BundlePin(
        bundle_version=manifest.bundle_version,
        digest=hashlib.sha256(raw).hexdigest(),
        model_role=manifest.model_role,
        feature_schema_version=manifest.feature_schema_version,
        extractor_version=manifest.extractor_version,
        extractor_asset_sha256=manifest.extractor_asset_sha256,
        training_manifest_hash=manifest.training_manifest_hash,
    )


def pin_client(path: Path, source_sha: str) -> ClientPin:
    """Chỉ nhận đúng bản build_exe.ps1 đóng từ source_sha; bản sửa dở có hậu tố nên cũng bị loại."""
    try:
        with zipfile.ZipFile(path) as archive:
            files = {item.filename for item in archive.infolist() if not item.is_dir()}
            if missing := {CLIENT_ROOT + n for n in (CLIENT_EXE, CLIENT_INFO, CLIENT_SUMS)} - files:
                raise ValueError(f"client không phải bản app đã đóng gói: thiếu {min(missing)}")
            built = json.loads(archive.read(CLIENT_ROOT + CLIENT_INFO))["source_sha"]
            if built != source_sha:
                raise ValueError(f"client build từ mã {built}, release ghi {source_sha}")
            lines = archive.read(CLIENT_ROOT + CLIENT_SUMS).decode("utf-8").splitlines()
            sums = {
                CLIENT_ROOT + name: digest for digest, name in (x.split("  ", 1) for x in lines)
            }
            if files != sums.keys() | {CLIENT_ROOT + CLIENT_SUMS}:
                raise ValueError("client thiếu hoặc thừa tệp so với SHA256SUMS")
            for name, digest in sums.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError(f"client hỏng: sai sha256 {name}")
    except (zipfile.BadZipFile, zlib.error, KeyError, TypeError) as error:
        raise ValueError(f"client không phải .zip của bản app đã đóng gói: {error}") from error
    return ClientPin(archive=path.name, sha256=sha256_file(path), client_version=CLIENT_VERSION)


def pin_illustrations(folder: Path) -> IllustrationPin:
    """folder: một thư mục snapshot do công cụ duyệt ảnh phát hành (snapshot.json và images/)."""
    raw = (folder / "snapshot.json").read_bytes()
    try:
        content = json.loads(raw)
        version = content["snapshot_version"]
        steps = [step for item in content["sets"] for step in item["steps"]]
        images = {f"{step['image_sha256']}.{step['image_type']}": step for step in steps}
    except (KeyError, TypeError) as error:
        raise ValueError("snapshot.json sai định dạng") from error
    if not images:
        raise ValueError("snapshot không có ảnh nào")
    if version != folder.resolve().name:
        raise ValueError(f"snapshot_version {version} khác tên thư mục {folder.name}")
    if {path.name for path in (folder / "images").iterdir()} != images.keys():
        raise ValueError("snapshot thiếu hoặc thừa ảnh")
    for name, step in images.items():
        if sha256_file(folder / "images" / name) != step["image_sha256"]:
            raise ValueError(f"snapshot hỏng: sai sha256 {name}")
    return IllustrationPin(
        snapshot_version=version, snapshot_sha256=hashlib.sha256(raw).hexdigest()
    )


def _head_sha() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--version", required=True)
    create.add_argument("--image", required=True, help="tên[:tag]@sha256:<digest>")
    create.add_argument("--bundle", required=True, type=Path)
    create.add_argument("--client", type=Path)
    create.add_argument("--illustrations", type=Path, help="thư mục snapshot ảnh đã duyệt")
    create.add_argument("--source-sha", help="mặc định HEAD")
    create.add_argument("--out", required=True, type=Path)
    client = commands.add_parser("client")
    client.add_argument("path", type=Path)
    client.add_argument("--source-sha", required=True)
    commands.add_parser("validate").add_argument("path", type=Path)
    commands.add_parser("schema")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            print(json.dumps(ReleaseManifest.model_json_schema(), ensure_ascii=False, indent=2))
        elif args.command == "validate":
            release = ReleaseManifest.model_validate_json(args.path.read_bytes())
            print(f"OK {release.release_version} {release.source_sha}")
        elif args.command == "client":
            pin = pin_client(args.path, args.source_sha)
            print(f"OK {pin.archive} {pin.sha256}")
        else:
            source_sha = args.source_sha or _head_sha()
            reference, _, digest = args.image.partition("@")
            release = ReleaseManifest(
                release_version=args.version,
                created_at=datetime.now(UTC).replace(microsecond=0),
                source_sha=source_sha,
                api_image=ApiImage(reference=reference, digest=digest),
                bundle=pin_bundle(args.bundle),
                client=pin_client(args.client, source_sha) if args.client else None,
                illustrations=pin_illustrations(args.illustrations) if args.illustrations else None,
            )
            # "x": manifest là bất biến, muốn đổi thì ra phiên bản mới.
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(release.model_dump_json(indent=2) + "\n")
            print(f"đã ghi {args.out}")
    except (ValidationError, ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"LỖI {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

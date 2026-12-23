"""Release manifest (releases/<phiên bản>.json): ghim mã, image API, bundle và client.

create --version v1.0.0 --image ghcr.io/...@sha256:... --bundle <thư mục> [--client app.zip] --out f
validate <tệp>      schema (in JSON Schema, bản lưu ở infra/release.schema.json)
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from signora.contracts.bundle import BundleManifest
from signora.contracts.results import CLIENT_VERSION, ModelRole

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


class ReleaseManifest(_Strict):
    format_version: Literal["release-v1"] = "release-v1"
    release_version: str = Field(pattern=r"^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$")
    created_at: datetime
    source_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    api_image: ApiImage
    bundle: BundlePin
    client: ClientPin | None = None  # None khi chưa phát hành kèm app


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
    create.add_argument("--source-sha", help="mặc định HEAD")
    create.add_argument("--out", required=True, type=Path)
    commands.add_parser("validate").add_argument("path", type=Path)
    commands.add_parser("schema")
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            print(json.dumps(ReleaseManifest.model_json_schema(), ensure_ascii=False, indent=2))
        elif args.command == "validate":
            release = ReleaseManifest.model_validate_json(args.path.read_bytes())
            print(f"OK {release.release_version} {release.source_sha}")
        else:
            reference, _, digest = args.image.partition("@")
            release = ReleaseManifest(
                release_version=args.version,
                created_at=datetime.now(UTC).replace(microsecond=0),
                source_sha=args.source_sha or _head_sha(),
                api_image=ApiImage(reference=reference, digest=digest),
                bundle=pin_bundle(args.bundle),
                client=ClientPin(
                    archive=args.client.name,
                    sha256=sha256_file(args.client),
                    client_version=CLIENT_VERSION,
                )
                if args.client
                else None,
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

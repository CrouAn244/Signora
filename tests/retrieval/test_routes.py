"""Route thật qua create_app + TestClient; clip và ảnh đều là byte tổng hợp."""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.api.app import create_app
from services.api.illustrations import IllustrationLibrary
from services.api.lookup_routes import (
    LazyBackend,
    LookupBackend,
    LookupConfig,
    MediaLibrary,
    _Resolver,
    create_lookup_router,
)
from services.api.settings import Settings
from signora.contracts.lookup import LookupResponse
from signora.contracts.results import ApiError
from signora.retrieval.catalog import Catalog, CatalogError, build_catalog
from signora.retrieval.service import HybridLookup
from signora.retrieval.snapshot import (
    Snapshot,
    SnapshotSet,
    SnapshotStep,
    pin_snapshot,
    revoke_sets,
    write_snapshot,
)
from tests.retrieval.helpers import make_catalog, write_media

CATALOG = make_catalog()
ENTRY = next(label.clips[0] for label in CATALOG.labels if label.source == "tự_tin")
OTHER = next(label.clips[0] for label in CATALOG.labels if label.source == "phở")


def png(tag: str) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + tag.encode()


def make_client(tmp_path: Path, catalog: Catalog = CATALOG) -> TestClient:
    clips = catalog.clips
    media = MediaLibrary(tmp_path / "phương tiện", clips)
    pictures = IllustrationLibrary(tmp_path / "minh hoạ", clips)
    service = HybridLookup(catalog, media=_Resolver(media, pictures))
    backend = LookupBackend(service, media, pictures, lambda: service.semantic_status, catalog)
    app = create_app(Settings(), routers=[create_lookup_router(lambda: backend)])
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    write_media(tmp_path / "phương tiện", CATALOG)
    return make_client(tmp_path)


def publish(root: Path, version: str, entry_id: str = ENTRY.entry_id, steps: int = 3) -> None:
    images = [png(f"{version}-{i}") for i in range(steps)]
    snapshot = Snapshot(
        snapshot_version=version,
        sets=[
            SnapshotSet(
                entry_id=entry_id,
                source_sha256=ENTRY.sha256,
                set_version="bo-1",
                steps=[
                    SnapshotStep(
                        step_index=i,
                        image_sha256=hashlib.sha256(data).hexdigest(),
                        image_type="png",
                        description_vi=f"bước {i} của {version}",
                    )
                    for i, data in enumerate(images, 1)
                ],
            )
        ],
    )
    write_snapshot(root, snapshot, {hashlib.sha256(d).hexdigest(): d for d in images})


def shown(client: TestClient) -> list[str]:
    """URL ảnh minh hoạ mà lookup trả cho 'tự tin'."""
    response = client.post("/v1/lookup", json={"text": "tự tin"})
    found = LookupResponse.model_validate_json(response.content)
    pictures = found.matches[0].variants[0].illustrations
    return [step.image_url for step in pictures.steps] if pictures else []


def assert_not_found(client: TestClient, url: str) -> None:
    response = client.get(url)
    assert response.status_code == 404
    assert ApiError.model_validate_json(response.content).code == "not_found"


# --- lookup ---


def test_lookup_returns_contract_with_playable_url(client: TestClient) -> None:
    response = client.post("/v1/lookup", json={"text": "Tự tin lắm"})
    assert response.status_code == 200
    found = LookupResponse.model_validate_json(response.content)
    variant = found.matches[0].variants[0]
    assert variant.video_url == f"/v1/media/{ENTRY.entry_id}"
    assert variant.region is None and variant.illustrations is None
    assert variant.attribution.startswith("VieSign-10K (Zenodo record 23610105)")
    assert variant.rights_status == "chưa xác minh từng clip, chỉ demo học tập local"
    assert client.get(variant.video_url).content == f"clip giả {ENTRY.entry_id}".encode()


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "a" * 501}, {"text": "a", "la": 1}])
def test_invalid_lookup_rejected(client: TestClient, body: dict[str, object]) -> None:
    response = client.post("/v1/lookup", json=body)
    assert response.status_code == 422
    assert ApiError.model_validate_json(response.content).code == "invalid_payload"


def test_lookup_text_is_never_logged(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    client.post("/v1/lookup", json={"text": "bimatcanhan phở"})
    client.post("/v1/lookup", json={"text": "bimatcanhan" * 60})
    logged = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert "http" in logged and "bimatcanhan" not in logged


def test_status_shows_why_semantic_is_off(client: TestClient) -> None:
    body = client.get("/v1/lookup/status").json()
    assert body["semantic"] == {"available": False, "detail": "chưa cấu hình model embedding"}
    assert body["playable_entries"] == body["entries"] == len(CATALOG.clips)
    assert body["illustrations"]["snapshot_version"] is None
    assert body["illustrations"]["problem"]


# --- media ---


def test_media_ranges(client: TestClient) -> None:
    url, size = f"/v1/media/{ENTRY.entry_id}", ENTRY.size_bytes
    whole = client.get(url)
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.headers["accept-ranges"] == "bytes"
    assert whole.headers["x-content-type-options"] == "nosniff"
    part = client.get(url, headers={"range": "bytes=2-5"})
    assert (part.status_code, part.content) == (206, whole.content[2:6])
    assert part.headers["content-range"] == f"bytes 2-5/{size}"
    assert client.get(url, headers={"range": "bytes=-3"}).content == whole.content[-3:]
    beyond = client.get(url, headers={"range": f"bytes={size}-"})
    assert beyond.status_code == 416 and beyond.headers["content-range"] == f"bytes */{size}"
    head = client.head(url)
    assert head.headers["content-length"] == str(size) and not head.content


@pytest.mark.parametrize(
    "entry", ["KHONGCO", "..%2f..%2fbi-mat", "..%5cbi-mat", "W0000B.mp4", "%00", "C:%5cbi-mat.mp4"]
)
def test_only_catalog_entries_are_served(tmp_path: Path, client: TestClient, entry: str) -> None:
    (tmp_path / "bi-mat.mp4").write_bytes(b"x")
    assert_not_found(client, f"/v1/media/{entry}")


def test_file_in_media_root_but_not_in_catalog_is_hidden(tmp_path: Path) -> None:
    write_media(tmp_path / "phương tiện", CATALOG)
    (tmp_path / "phương tiện" / "VTV0001.mp4").write_bytes(b"x")
    assert_not_found(make_client(tmp_path), "/v1/media/VTV0001")


@pytest.mark.parametrize("change", ["missing", "resized", "directory"])
def test_missing_or_replaced_file_has_no_url(tmp_path: Path, change: str) -> None:
    write_media(tmp_path / "phương tiện", CATALOG)
    path = tmp_path / "phương tiện" / ENTRY.file_name
    path.unlink()
    if change == "resized":
        path.write_bytes(b"ngan")
    elif change == "directory":
        path.mkdir()
    client = make_client(tmp_path)
    found = LookupResponse.model_validate_json(
        client.post("/v1/lookup", json={"text": "tự tin"}).content
    )
    assert found.matches[0].variants[0].video_url is None
    assert_not_found(client, f"/v1/media/{ENTRY.entry_id}")


def test_clip_that_failed_to_decode_has_no_url(tmp_path: Path) -> None:
    """Tệp còn nguyên nhưng lúc kiểm dữ liệu không giải mã được: vẫn trả nhãn, không trả clip."""
    broken = replace(ENTRY, decode_ok=False)
    catalog = build_catalog([("tự_tin", broken), ("phở", OTHER)])
    write_media(tmp_path / "phương tiện", catalog)
    client = make_client(tmp_path, catalog)
    urls = {}
    for text in ("tự tin", "phở"):
        response = client.post("/v1/lookup", json={"text": text})
        found = LookupResponse.model_validate_json(response.content)
        urls[text] = [variant.video_url for variant in found.matches[0].variants]
        assert found.matches[0].variants[0].attribution
    assert urls == {"tự tin": [None], "phở": [f"/v1/media/{OTHER.entry_id}"]}
    assert_not_found(client, f"/v1/media/{ENTRY.entry_id}")
    assert client.get("/v1/lookup/status").json()["playable_entries"] == 1


def test_file_removed_after_start_is_404(tmp_path: Path, client: TestClient) -> None:
    (tmp_path / "phương tiện" / ENTRY.file_name).unlink()
    assert_not_found(client, f"/v1/media/{ENTRY.entry_id}")


@pytest.mark.parametrize("when", ["before", "after"])
def test_symlink_is_not_followed(tmp_path: Path, when: str) -> None:
    write_media(tmp_path / "phương tiện", CATALOG)
    outside = tmp_path / "ngoai.mp4"
    outside.write_bytes(b"x" * ENTRY.size_bytes)
    path = tmp_path / "phương tiện" / ENTRY.file_name

    def link() -> None:
        path.unlink()
        try:
            path.symlink_to(outside)
        except OSError:
            pytest.skip("Windows chưa cho tạo symlink")

    if when == "before":
        link()
    client = make_client(tmp_path)
    if when == "after":
        link()
    assert_not_found(client, f"/v1/media/{ENTRY.entry_id}")


# --- minh hoạ ---


def test_pinned_set_is_served_completely(tmp_path: Path, client: TestClient) -> None:
    root = tmp_path / "minh hoạ"
    publish(root, "s1")
    assert shown(client) == [], "chưa ghim thì chưa phục vụ"
    pin_snapshot(root, "s1")
    urls = shown(make_client(tmp_path))
    assert urls == [f"/v1/illustrations/{ENTRY.entry_id}/bo-1/{i}" for i in (1, 2, 3)]
    fresh = make_client(tmp_path)
    for index, url in enumerate(urls):
        response = fresh.get(url)
        assert response.content == png(f"s1-{index}")
        assert response.headers["content-type"] == "image/png"
        assert response.headers["cache-control"] == "no-store"
    assert_not_found(fresh, f"/v1/illustrations/{ENTRY.entry_id}/bo-1/4")
    assert_not_found(fresh, f"/v1/illustrations/{ENTRY.entry_id}/bo-2/1")
    assert_not_found(fresh, f"/v1/illustrations/{OTHER.entry_id}/bo-1/1")


def _delete_image(root: Path) -> None:
    next((root / "snapshots/s1/images").iterdir()).unlink()


def _corrupt_image(root: Path) -> None:
    next((root / "snapshots/s1/images").iterdir()).write_bytes(png("khac"))


def _revoke(root: Path) -> None:
    revoke_sets(root, [f"{ENTRY.entry_id}/bo-1"])


def _edit_snapshot(root: Path) -> None:
    path = root / "snapshots/s1/snapshot.json"
    path.write_bytes(path.read_bytes().replace(b" 1 ", b" 9 "))


def _drop_revocations(root: Path) -> None:
    (root / "revoked.json").unlink()


def _unpin(root: Path) -> None:
    (root / "pin.json").unlink()


@pytest.mark.parametrize(
    "damage",
    [_delete_image, _corrupt_image, _revoke, _edit_snapshot, _drop_revocations, _unpin],
)
def test_incomplete_or_revoked_set_falls_back_to_clip(
    tmp_path: Path, client: TestClient, damage: Callable[[Path], None]
) -> None:
    root = tmp_path / "minh hoạ"
    publish(root, "s1")
    pin_snapshot(root, "s1")
    url = f"/v1/illustrations/{ENTRY.entry_id}/bo-1/"
    assert client.get(url + "2").status_code == 200
    damage(root)
    for step in "123":
        assert_not_found(client, url + step)
    fresh = make_client(tmp_path)
    assert shown(fresh) == []
    assert fresh.get(f"/v1/media/{ENTRY.entry_id}").status_code == 200


def test_set_for_another_clip_revision_is_ignored(tmp_path: Path, client: TestClient) -> None:
    root = tmp_path / "minh hoạ"
    publish(root, "s1", entry_id=OTHER.entry_id)  # source_sha256 là của ENTRY
    pin_snapshot(root, "s1")
    assert_not_found(client, f"/v1/illustrations/{OTHER.entry_id}/bo-1/1")


def test_rollback_does_not_restore_revoked_set(tmp_path: Path, client: TestClient) -> None:
    root = tmp_path / "minh hoạ"
    url = f"/v1/illustrations/{ENTRY.entry_id}/bo-1/1"
    publish(root, "s1")
    publish(root, "s2")
    pin_snapshot(root, "s2")
    assert client.get(url).content == png("s2-0")
    pin_snapshot(root, "s1")
    assert client.get(url).content == png("s1-0"), "đổi ghim có hiệu lực không cần khởi động lại"
    revoke_sets(root, [f"{ENTRY.entry_id}/bo-1"])
    pin_snapshot(root, "s2")
    assert_not_found(client, url)


# --- nạp chậm ---


def test_lazy_backend_reports_problem_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def build(_: LookupConfig) -> LookupBackend:
        calls.append(1)
        raise CatalogError("chưa seed danh mục")

    backend = LazyBackend(LookupConfig("postgresql://u:matkhau@127.0.0.1:1/x"), build)
    app = create_app(
        Settings(), routers=[create_lookup_router(backend)], checks={"lookup": backend.problem}
    )
    client = TestClient(app, base_url="http://127.0.0.1")
    response = client.post("/v1/lookup", json={"text": "phở"})
    assert response.status_code == 503
    assert ApiError.model_validate_json(response.content).details == ["chưa seed danh mục"]
    assert "lookup: chưa seed danh mục" in client.get("/readyz").json()["details"]
    assert len(calls) == 1, "không dồn dập thử lại"
    monkeypatch.setattr("services.api.lookup_routes._RETRY_AFTER_S", 0)
    client.post("/v1/lookup", json={"text": "phở"})
    assert len(calls) == 2


def test_unreachable_database_does_not_leak_credentials() -> None:
    backend = LazyBackend(LookupConfig("postgresql://u:matkhau@127.0.0.1:1/x"))
    problem = backend.problem()
    assert problem is not None and "matkhau" not in problem

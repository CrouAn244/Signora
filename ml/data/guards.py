"""Chốt chặn rò rỉ, gọi ở mọi đường học và chọn tham số (cả pretrain, scaler, calibration).

Không tin cột trong manifest: signer, nhãn, hash và partition được tra lại theo video_id trong
danh mục canonical. Clip không có trong danh mục bị từ chối.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ml.data import manifests
from ml.data.manifests import CORE, SUPPLEMENTAL, UNKNOWN_ROLES, Manifest, ManifestRow
from ml.data.viesign import EXCLUDED, Catalog, Clip, DataError, default_catalog
from signora.contracts.bundle import Vocabulary


class LeakageError(DataError):
    """Dữ liệu vi phạm giao thức độc lập signer hoặc tách nhánh evaluation/app."""


def _canonical(row: ManifestRow, catalog: Catalog) -> Clip:
    clip = catalog.get(row.video_id)
    if clip is None:
        raise LeakageError(f"{row.video_id}: không có trong danh mục canonical")
    if (row.sha256, row.source_label, row.signer, row.partition) != (
        clip.sha256,
        clip.label,
        clip.signer,
        clip.signer_partition,
    ):
        raise LeakageError(f"{row.video_id}: manifest lệch danh mục canonical")
    if clip.signer_partition == "test":
        raise LeakageError(f"{row.video_id}: signer SI447-test không được học hay chọn tham số")
    if row.video_id in manifests.SAME_TAKE_AS_TEST:
        raise LeakageError(f"{row.video_id}: cùng lần quay với một clip test")
    if clip.signer_partition not in ("train", "val"):
        raise LeakageError(f"{row.video_id}: signer chưa được gán partition")
    return clip


def _tier_ok(row: ManifestRow, clip: Clip) -> bool:
    if row.data_tier == CORE:
        return clip.row_partition == clip.signer_partition
    return row.data_tier == SUPPLEMENTAL and clip.row_partition == EXCLUDED


def guard_fit(
    rows: Iterable[ManifestRow], vocabulary: Vocabulary, catalog: Catalog | None = None
) -> None:
    """Các dòng sắp dùng để fit bất cứ thứ gì: trọng số, scaler, PCA, thống kê chuẩn hoá."""
    catalog = default_catalog() if catalog is None else catalog
    for row in rows:
        clip = _canonical(row, catalog)
        if row.label_id is None or not _tier_ok(row, clip):
            raise LeakageError(f"{row.video_id}: {row.data_tier} không được dùng để học")
        if row.data_tier == CORE and clip.row_partition != "train":
            raise LeakageError(f"{row.video_id}: SI447-val lõi không được vào tập học")
        if vocabulary != "app-demo" and row.data_tier != CORE:
            raise LeakageError(f"{row.video_id}: evaluation chỉ học SI447-train")


def guard_selection(
    rows: Iterable[ManifestRow],
    manifest: Manifest,
    fit: Sequence[ManifestRow],
    catalog: Catalog | None = None,
) -> None:
    """Các dòng dùng chọn checkpoint, tham số, ngưỡng; phải tách hẳn khỏi fit."""
    catalog = default_catalog() if catalog is None else catalog
    signers = {row.signer for row in fit}
    hashes = {row.sha256 for row in fit}
    known = {label.source_label for label in manifest.labels}
    for row in rows:
        clip = _canonical(row, catalog)
        if row.role not in ("val", "unknown_val"):
            raise LeakageError(f"{row.video_id}: role {row.role} không dùng để chọn tham số")
        if manifest.vocabulary != "app-demo" and clip.signer_partition != "val":
            raise LeakageError(f"{row.video_id}: evaluation chỉ chọn tham số trên signer val")
        if row.role == "unknown_val":
            if clip.label in known or clip.row_partition != EXCLUDED:
                raise LeakageError(f"{row.video_id}: lớp đã biết nằm trong pool âm")
        elif not _tier_ok(row, clip):
            raise LeakageError(f"{row.video_id}: data_tier lệch nguồn")
        if row.signer in signers:
            raise LeakageError(f"{row.video_id}: signer có ở cả tập học và tập chọn tham số")
        if row.sha256 in hashes:
            raise LeakageError(f"{row.video_id}: trùng byte với tập học")


@dataclass(frozen=True, slots=True)
class LearningData:
    train: list[ManifestRow]
    val: list[ManifestRow]
    unknown_val: list[ManifestRow]


def learning_data(manifest: Manifest, catalog: Catalog | None = None) -> LearningData:
    """Lối vào duy nhất cho trainer; không bao giờ trả dòng test."""
    data = LearningData(
        manifest.rows("train"), manifest.rows("val"), manifest.rows(UNKNOWN_ROLES[0])
    )
    if not data.train or not data.val:
        raise DataError(f"{manifest.vocabulary}: thiếu train hoặc val")
    guard_fit(data.train, manifest.vocabulary, catalog)
    guard_selection(data.val + data.unknown_val, manifest, data.train, catalog)
    return data


def refit_rows(manifest: Manifest, catalog: Catalog | None = None) -> list[ManifestRow]:
    """App: train + app-dev thuộc SI447-train, cho lần fit cuối sau khi đã khoá tham số.

    Khởi tạo app từ checkpoint evaluation thì phần app-dev này đã được checkpoint đó học; khi ấy
    chỉ app-dev có partition=val còn độc lập signer.
    """
    if manifest.vocabulary != "app-demo":
        raise LeakageError("evaluation không refit trên validation")
    data = learning_data(manifest, catalog)
    rows = data.train + [row for row in data.val if row.partition == "train"]
    guard_fit(rows, manifest.vocabulary, catalog)
    return rows

"""SVM RBF một-đối-một chạy bằng numpy từ mảng npz: không pickle, không cần scikit-learn."""

import io
from dataclasses import dataclass, fields
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
_INTEGERS = {"n_support", "class_ids", "num_labels"}


@dataclass(frozen=True, slots=True)
class SvmModel:
    mean: Array  # [D]
    scale: Array  # [D]
    pca_mean: Array  # [D]
    pca_components: Array  # [K, D]
    support_vectors: Array  # [S, K], xếp theo lớp
    dual_coef: Array  # [C-1, S], quy ước libsvm
    intercept: Array  # [C(C-1)/2]
    n_support: NDArray[np.int64]  # [C]
    gamma: Array  # []
    class_ids: NDArray[np.int64]  # [C], label_id tăng dần của từng lớp SVM
    num_labels: NDArray[np.int64]  # []; lớn hơn C khi có nhãn không còn clip train hợp lệ

    def __post_init__(self) -> None:
        classes, support = self.n_support.shape[0], self.support_vectors.shape[0]
        k, d = self.pca_components.shape
        expected = {
            "mean": (d,),
            "scale": (d,),
            "pca_mean": (d,),
            "support_vectors": (support, k),
            "dual_coef": (classes - 1, support),
            "intercept": (classes * (classes - 1) // 2,),
            "gamma": (),
            "class_ids": (classes,),
            "num_labels": (),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"svm.{name}: cần shape {shape}")
        if any(not np.isfinite(getattr(self, f.name)).all() for f in fields(self)):
            raise ValueError("svm: có NaN hoặc Inf")
        if (self.n_support < 1).any() or self.n_support.sum() != support:
            raise ValueError("svm.n_support không khớp số vector")
        if (self.scale <= 0).any() or self.gamma <= 0:
            raise ValueError("svm: scale và gamma phải dương")
        ids = self.class_ids
        if classes < 2 or (np.diff(ids) <= 0).any() or ids[0] < 0 or ids[-1] >= self.num_labels:
            raise ValueError("svm.class_ids không hợp lệ")

    @property
    def classes(self) -> int:
        return int(self.num_labels)

    @property
    def input_dim(self) -> int:
        return int(self.mean.shape[0])

    @classmethod
    def from_sklearn(cls, scaler: Any, pca: Any, svc: Any, num_labels: int) -> Self:
        # Với 2 lớp, scikit-learn đảo dấu hệ số công khai so với libsvm.
        sign = -1.0 if len(svc.classes_) == 2 else 1.0
        return cls(
            mean=np.asarray(scaler.mean_, dtype=np.float64),
            scale=np.asarray(scaler.scale_, dtype=np.float64),
            pca_mean=np.asarray(pca.mean_, dtype=np.float64),
            pca_components=np.asarray(pca.components_, dtype=np.float64),
            support_vectors=np.asarray(svc.support_vectors_, dtype=np.float64),
            dual_coef=sign * np.asarray(svc.dual_coef_, dtype=np.float64),
            intercept=sign * np.asarray(svc.intercept_, dtype=np.float64),
            n_support=np.asarray(svc.n_support_, dtype=np.int64),
            gamma=np.asarray(svc._gamma, dtype=np.float64),
            class_ids=np.asarray(svc.classes_, dtype=np.int64),
            num_labels=np.asarray(num_labels, dtype=np.int64),
        )

    def to_bytes(self) -> bytes:
        buffer = io.BytesIO()
        np.savez(buffer, **{f.name: getattr(self, f.name) for f in fields(self)})
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            names = {f.name for f in fields(cls)}
            if set(archive.files) != names:
                raise ValueError("svm: npz thiếu hoặc thừa mảng")
            arrays = {
                name: archive[name].astype(np.int64 if name in _INTEGERS else np.float64)
                for name in names
            }
        return cls(**arrays)

    def logits(self, features: NDArray[Any]) -> Array:
        """[N, D] -> [N, C]: số phiếu một-đối-một + phần độ tin, bằng decision_function 'ovr'.

        Nhãn SVM chưa từng học nhận -1, thấp hơn mọi lớp đã học.
        """
        x = (np.asarray(features, dtype=np.float64) - self.mean) / self.scale
        x = (x - self.pca_mean) @ self.pca_components.T
        sv = self.support_vectors
        distance = (x**2).sum(1)[:, None] - 2 * x @ sv.T + (sv**2).sum(1)
        kernel = np.exp(-self.gamma * np.maximum(distance, 0))
        starts = np.concatenate([[0], np.cumsum(self.n_support)[:-1]])
        count = len(self.n_support)
        i, j = np.triu_indices(count, k=1)
        result = np.full((len(x), self.classes), -1.0)
        for n, row in enumerate(kernel):  # từng mẫu một: 447 lớp cần khoảng 1,6 MB mỗi mẫu
            # part[r, c] = tổng dual[r, s] * K[s] trên các vector s của lớp c
            part = np.add.reduceat(self.dual_coef * row, starts, axis=1)
            decision = part[j - 1, i] + part[i, j] + self.intercept
            votes = np.bincount(np.where(decision >= 0, i, j), minlength=count)
            confidence = np.bincount(i, decision, count)
            confidence -= np.bincount(j, decision, count)
            result[n, self.class_ids] = votes + confidence / (3 * (np.abs(confidence) + 1))
        return result

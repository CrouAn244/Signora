"""MLflow: log run và đăng ký bundle. Chỉ có số tổng hợp, không có ID clip hay người.

URI lấy từ MLFLOW_TRACKING_URI; không đặt thì dùng sqlite ngoài Git ở D:/signora-derived/mlflow.
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from signora.bundle import BundleRecognizer, bundle_digest, load_bundle
from signora.contracts.results import ModelRole

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DEFAULT_ROOT = Path("D:/signora-derived/mlflow")
# Mỗi vocab một experiment và một registered model; không đăng ký chéo.
NAMESPACES = {
    "evaluation-subset": "signora-eval-subset",
    "evaluation-447": "signora-eval-447",
    "app-demo": "signora-app-demo",
}


def namespace(vocabulary: str, data_kind: str) -> str:
    name = NAMESPACES[vocabulary]
    return name if data_kind == "viesign" else f"{data_kind}-{name}"


def flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            result |= flatten(item, f"{prefix}{key}.")
        else:
            result[f"{prefix}{key}"] = item
    return result


class Tracker:
    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        import mlflow

        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not uri:
            root.mkdir(parents=True, exist_ok=True)
            uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
        # Với sqlite, client tự chọn nơi để artifact; không chỉ rõ thì MLflow ghi vào ./mlruns.
        self._artifacts = (root / "artifacts").resolve().as_uri() if "sqlite" in uri else None
        self._uri = uri
        self._client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)

    def _experiment(self, name: str) -> str:
        found = self._client.get_experiment_by_name(name)
        if found is not None:
            return str(found.experiment_id)
        location = f"{self._artifacts}/{name}" if self._artifacts else None
        return str(self._client.create_experiment(name, artifact_location=location))

    def log_run(
        self,
        record: Mapping[str, Any],
        history: Sequence[Mapping[str, float]],
        bundle_dir: Path,
    ) -> dict[str, str]:
        """Trả run_id và phiên bản trong registry; vocab lệch bundle là lỗi."""
        from mlflow.entities import Metric, Param, RunTag

        manifest = load_bundle(bundle_dir).manifest
        if manifest.vocabulary != record["vocabulary"]:
            raise ValueError("bundle không thuộc namespace của run")
        name = namespace(record["vocabulary"], record["data_kind"])
        run = self._client.create_run(self._experiment(name), run_name=record["run"])
        run_id = str(run.info.run_id)
        flat = flatten({k: v for k, v in record.items() if k != "trials"})
        numbers = {
            k: float(v)
            for k, v in flat.items()
            if k.startswith(("val_metrics.", "rejection.", "fit.")) and _is_number(v)
        }
        params = {k: v for k, v in flat.items() if k not in numbers and v is not None}
        metrics = [Metric(k, v, 0, 0) for k, v in numbers.items()]
        metrics += [
            Metric(f"epoch.{k}", float(v), 0, int(entry["epoch"]))
            for entry in history
            for k, v in entry.items()
            if k != "epoch"
        ]
        for start in range(0, len(metrics), 900):
            self._client.log_batch(run_id, metrics=metrics[start : start + 900])
        self._client.log_batch(
            run_id,
            params=[Param(k, str(v)[:6000]) for k, v in params.items()][:100],
            tags=[
                RunTag("model_role", manifest.model_role),
                RunTag("code_sha", manifest.code_sha),
                RunTag("training_manifest_hash", manifest.training_manifest_hash),
                RunTag("data_kind", record["data_kind"]),
            ],
        )
        self._client.log_artifacts(run_id, str(bundle_dir), "bundle")
        self._client.set_terminated(run_id)
        return {"run_id": run_id, "version": self._register(name, run_id, bundle_dir, manifest)}

    def _register(self, name: str, run_id: str, bundle_dir: Path, manifest: Any) -> str:
        from mlflow.exceptions import MlflowException

        try:
            self._client.create_registered_model(name)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        source = f"{self._client.get_run(run_id).info.artifact_uri}/bundle"
        tags = {
            "bundle_version": manifest.bundle_version,
            "bundle_digest": bundle_digest(bundle_dir),
            "model_kind": manifest.model_kind,
            "model_role": manifest.model_role,
            "seed": str(manifest.seed),
        }
        version = self._client.create_model_version(name, source, run_id, tags=tags)
        return str(version.version)

    def set_alias(self, name: str, alias: str, version: str) -> None:
        self._client.set_registered_model_alias(name, alias, version)

    def load(self, name: str, version_or_alias: str, destination: Path) -> BundleRecognizer:
        """Tải bundle từ registry về thư mục mới, kiểm digest đã ghi lúc đăng ký và vai trò."""
        import mlflow

        if version_or_alias.isdigit():
            version = self._client.get_model_version(name, version_or_alias)
        else:
            version = self._client.get_model_version_by_alias(name, version_or_alias)
        destination.mkdir(parents=True)
        local = mlflow.artifacts.download_artifacts(
            artifact_uri=version.source, dst_path=str(destination), tracking_uri=self._uri
        )
        role: ModelRole = "app_demo" if name.endswith(NAMESPACES["app-demo"]) else "evaluation"
        return load_bundle(
            Path(local), expected_role=role, expected_digest=version.tags["bundle_digest"]
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)

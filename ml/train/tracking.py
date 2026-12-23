"""MLflow: log run và đăng ký bundle. Chỉ có số tổng hợp, không có ID clip hay người.

URI lấy từ MLFLOW_TRACKING_URI; không đặt thì dùng sqlite ngoài Git ở D:/signora-derived/mlflow.
MLflow chỉ là bản sao: kết quả nằm ở run.json. Đẩy bù những run chưa ghi được:

python -m ml.train.tracking --runs-root <thư mục kết quả>
"""

import argparse
import contextlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from signora.bundle import BundleRecognizer, bundle_digest, load_bundle
from signora.contracts.results import ModelRole

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# Mặc định của MLflow thử lại vài phút mỗi lần gọi; server chết thì để đẩy bù sau.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")

DEFAULT_ROOT = Path("D:/signora-derived/mlflow")
TRACKING_FILE = "mlflow.json"  # cạnh run.json, vì run.json không được đổi sau freeze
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


class RunLogger(Protocol):
    def log_run(
        self,
        record: Mapping[str, Any],
        history: Sequence[Mapping[str, float]],
        bundle_dir: Path,
    ) -> dict[str, str]: ...


@dataclass(frozen=True, slots=True)
class Downloaded:
    """Bundle tải từ registry, đã kiểm digest và vai trò."""

    recognizer: BundleRecognizer
    path: Path
    version: str
    run_id: str
    digest: str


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

    def check(self) -> None:
        """Raise khi không gọi được server hoặc không mở được kho."""
        self._client.search_experiments(max_results=1)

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
        manifest = load_bundle(bundle_dir).manifest
        if manifest.vocabulary != record["vocabulary"]:
            raise ValueError("bundle không thuộc namespace của run")
        name = namespace(record["vocabulary"], record["data_kind"])
        run = self._client.create_run(self._experiment(name), run_name=record["run"])
        run_id = str(run.info.run_id)
        try:
            self._log_content(run_id, record, history, bundle_dir, manifest)
            version = self._register(name, run_id, bundle_dir, manifest)
        except Exception:
            with contextlib.suppress(Exception):  # server có thể đã chết hẳn; giữ lỗi gốc
                self._client.set_terminated(run_id, status="FAILED")
            raise
        self._client.set_terminated(run_id)
        return {"run_id": run_id, "version": version}

    def _log_content(
        self,
        run_id: str,
        record: Mapping[str, Any],
        history: Sequence[Mapping[str, float]],
        bundle_dir: Path,
        manifest: Any,
    ) -> None:
        from mlflow.entities import Metric, Param, RunTag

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
        listed = [Param(k, str(v)[:6000]) for k, v in params.items()]
        for start in range(0, len(listed), 100):  # trần của MLflow mỗi lần gọi
            self._client.log_batch(run_id, params=listed[start : start + 100])
        self._client.log_batch(
            run_id,
            tags=[
                RunTag("model_role", manifest.model_role),
                RunTag("code_sha", manifest.code_sha),
                RunTag("training_manifest_hash", manifest.training_manifest_hash),
                RunTag("data_kind", record["data_kind"]),
            ],
        )
        self._client.log_artifacts(run_id, str(bundle_dir), "bundle")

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

    def _version(self, name: str, version_or_alias: str) -> Any:
        if version_or_alias.isdigit():
            return self._client.get_model_version(name, version_or_alias)
        return self._client.get_model_version_by_alias(name, version_or_alias)

    def load(self, name: str, version_or_alias: str, destination: Path) -> BundleRecognizer:
        """Tải bundle từ registry về thư mục mới, kiểm digest đã ghi lúc đăng ký và vai trò."""
        return self.download(name, version_or_alias, destination).recognizer

    def download(self, name: str, version_or_alias: str, destination: Path) -> Downloaded:
        import mlflow

        version = self._version(name, version_or_alias)
        destination.mkdir(parents=True)
        local = mlflow.artifacts.download_artifacts(
            artifact_uri=version.source, dst_path=str(destination), tracking_uri=self._uri
        )
        role: ModelRole = "app_demo" if name.endswith(NAMESPACES["app-demo"]) else "evaluation"
        digest = version.tags["bundle_digest"]
        recognizer = load_bundle(Path(local), expected_role=role, expected_digest=digest)
        return Downloaded(
            recognizer, Path(local), str(version.version), str(version.run_id), digest
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def connect() -> Tracker:
    tracker = Tracker()
    tracker.check()
    return tracker


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def push_run(tracker: RunLogger, run_dir: Path) -> bool:
    """Ghi một run đã xong lên MLflow. Lỗi chỉ được cảnh báo và ghi vào mlflow.json."""
    state: dict[str, Any] = {"at": datetime.now(UTC).isoformat(timespec="seconds")}
    try:
        logged = tracker.log_run(
            _read(run_dir / "run.json"), _read(run_dir / "history.json"), run_dir / "bundle"
        )
        state |= {"status": "logged", **logged}
        ok = True
    except Exception as error:
        ok = False
        state |= {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        print(f"cảnh báo: {run_dir.name} chưa ghi được MLflow, đẩy bù sau: {error}", flush=True)
    with contextlib.suppress(OSError):  # thiếu tệp này thì run được coi là chưa đẩy
        (run_dir / TRACKING_FILE).write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return ok


def pending_runs(root: Path) -> list[Path]:
    """Thư mục các run đã xong nhưng chưa có trên MLflow."""
    return [
        path.parent
        for path in sorted(root.glob("*/*/run.json"))
        if not (path.parent / TRACKING_FILE).is_file()
        or _read(path.parent / TRACKING_FILE)["status"] != "logged"
    ]


def push_pending(tracker: RunLogger, root: Path) -> tuple[int, int]:
    """Số run đẩy được và số run còn lỗi."""
    results = [push_run(tracker, run_dir) for run_dir in pending_runs(root)]
    return sum(results), len(results) - sum(results)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        tracker = connect()
    except Exception as error:
        parser.exit(2, f"không kết nối được MLflow: {error}\n")
    done, failed = push_pending(tracker, args.runs_root)
    print(f"đã đẩy {done} run, lỗi {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Kiểm MLflow trong Compose bằng dữ liệu tổng hợp: ghi run, artifact, đăng ký, tải lại, dọn.

python scripts/smoke_mlflow.py [--uri http://127.0.0.1:5001]
"""

import argparse
import secrets
import tempfile
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="http://127.0.0.1:5001")
    args = parser.parse_args(argv)

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(args.uri)
    client = MlflowClient()
    name = f"smoke-{secrets.token_hex(4)}"
    payload = secrets.token_bytes(200_000)
    experiment = client.create_experiment(name)
    try:
        run = client.create_run(experiment).info.run_id
        client.log_param(run, "seed", 0)
        client.log_metric(run, "macro_f1", 0.5)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "bundle.bin"
            source.write_bytes(payload)
            client.log_artifact(run, str(source), "bundle")
        client.set_terminated(run)

        client.create_registered_model(name)
        version = client.create_model_version(name, f"runs:/{run}/bundle", run).version
        client.set_registered_model_alias(name, "candidate", version)
        found = client.get_model_version_by_alias(name, "candidate")
        with tempfile.TemporaryDirectory() as folder:
            local = Path(
                mlflow.artifacts.download_artifacts(f"models:/{name}@candidate", dst_path=folder)
            )
            restored = (local / "bundle.bin").read_bytes()
        logged = client.get_run(run).data
        if (found.version, restored, logged.metrics, logged.params) != (
            version,
            payload,
            {"macro_f1": 0.5},
            {"seed": "0"},
        ):
            print("FAIL dữ liệu đọc lại khác dữ liệu đã ghi")
            return 1
    finally:
        try:
            client.delete_registered_model(name)
        finally:
            client.delete_experiment(experiment)
    print(f"PASS MLflow {args.uri}: run, artifact {len(payload)} byte, registry alias, tải lại")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

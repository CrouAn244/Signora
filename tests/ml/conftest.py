import json
from pathlib import Path

import pytest

from ml.train.clips import SyntheticSource
from ml.train.config import DEFAULT_CONFIG, ExperimentConfig, RunSpec

# Đủ nhỏ để chạy CPU vài giây; không dùng để kết luận chất lượng.
SOURCE = SyntheticSource(classes=5, train_per_class=6, eval_per_class=4, unknown_classes=4)


@pytest.fixture(autouse=True)
def no_repo_segmentation_lock(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test dùng manifest giả nên không được đọc tệp khoá thật trong configs/ của repo."""
    empty = tmp_path_factory.mktemp("segmentation")
    monkeypatch.setattr("ml.train.segmentation.SEGMENTATION_DIR", empty)


def tiny_config(**budget: float) -> ExperimentConfig:
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["seeds"] = [0, 1]
    raw["svm"] |= {"c": [1, 10], "gamma_scale": [0.3], "pca_components": 16}
    raw["networks"] = {
        "gru": {"width": 12, "layers": 1, "dropout": 0.1},
        "tcn": {"width": 12, "layers": 2, "dropout": 0.1},
        "stgcn": {"width": 6, "layers": 2, "dropout": 0.1},
    }
    raw["budget"] |= {"max_epochs": 4, "patience": 4, "batch_size": 16, "warmup_epochs": 1}
    raw["budget"] |= budget
    return ExperimentConfig.model_validate_json(json.dumps(raw))


@pytest.fixture(scope="session")
def config() -> ExperimentConfig:
    return tiny_config()


@pytest.fixture(scope="session")
def svm_only(tmp_path_factory: pytest.TempPathFactory, config: ExperimentConfig) -> Path:
    """Chỉ một run SVM đã xong, không cần torch; test chép ra trước khi sửa."""
    pytest.importorskip("sklearn")
    from ml.train.run_all import claim_root, reproduce_command
    from ml.train.runs import execute_run

    root = tmp_path_factory.mktemp("svm")
    claim_root(root, "synthetic")
    features = (config.features("svm"), config.features("gru"))
    execute_run(
        RunSpec("evaluation-subset", "svm", 0),
        SOURCE.learning("evaluation-subset", features),
        config,
        data_kind="synthetic",
        root=root,
        sha="test-sha",
        device="cpu",
        tracker=None,
        command=reproduce_command("evaluation-subset", "synthetic", ("--device", "cpu")),
    )
    return root


@pytest.fixture(scope="session")
def finished(tmp_path_factory: pytest.TempPathFactory, config: ExperimentConfig) -> Path:
    """Toàn ma trận tổng hợp đã chạy xong; test không được sửa thư mục này."""
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from ml.train.run_all import run_all

    root = tmp_path_factory.mktemp("runs")
    status = run_all(
        SOURCE,
        ("evaluation-subset", "evaluation-447", "app-demo"),
        root=root,
        config=config,
        sha="test-sha",
        device="cpu",
        tracker=None,
    )
    assert set(status.values()) == {"done"}
    return root

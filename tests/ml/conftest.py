import json
from pathlib import Path

import pytest

from ml.train.clips import SyntheticSource
from ml.train.config import DEFAULT_CONFIG, ExperimentConfig

# Đủ nhỏ để chạy CPU vài giây; không dùng để kết luận chất lượng.
SOURCE = SyntheticSource(classes=5, train_per_class=6, eval_per_class=4, unknown_classes=4)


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

"""Model BERT tí hon trọng số ngẫu nhiên: kiểm ghim hash, pooling và chạy không mạng."""

import hashlib
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from signora.retrieval.embedding import (
    E5_SMALL,
    EmbeddingModel,
    Encoder,
    ModelUnavailable,
    verify_model,
)


def test_verify_model_needs_every_pinned_file(tmp_path: Path) -> None:
    model = replace(E5_SMALL, files={"a.bin": hashlib.sha256(b"x").hexdigest()})
    with pytest.raises(ModelUnavailable, match=r"thiếu tệp model a\.bin"):
        verify_model(model, tmp_path)
    path = model.directory(tmp_path) / "a.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"y")
    with pytest.raises(ModelUnavailable, match="sai hash"):
        verify_model(model, tmp_path)
    path.write_bytes(b"x")
    assert verify_model(model, tmp_path) == path.parent


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[EmbeddingModel, Path]:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("models")
    model = replace(E5_SMALL, repo="test/tiny", revision="r" * 40, dimension=16)
    directory = model.directory(root)
    directory.mkdir(parents=True)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":", "me", "di"]
    (directory / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizerFast(str(directory / "vocab.txt")).save_pretrained(directory)
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(words),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    transformers.BertModel(config).save_pretrained(directory)
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()
    }
    return replace(model, files=files), root


def test_encoder_is_normalized_batch_independent_and_prefixed(
    tiny: tuple[EmbeddingModel, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("không được gọi mạng")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    encoder = Encoder(*tiny)
    both = encoder.queries(["me", "me di me di me"])
    assert both.shape == (2, 16) and both.dtype == np.float32
    assert np.linalg.norm(both, axis=1) == pytest.approx([1, 1], abs=1e-5)
    # Phần đệm không được lọt vào trung bình: mã hoá riêng phải ra như mã hoá chung lô.
    assert encoder.queries(["me"])[0] == pytest.approx(both[0], abs=1e-5)
    assert not np.allclose(encoder.passages(["me"])[0], both[0], atol=1e-3)

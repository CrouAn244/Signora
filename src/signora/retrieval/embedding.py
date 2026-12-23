"""Model embedding chạy offline từ thư mục local đã ghim revision và hash."""

import hashlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class EmbeddingModel:
    repo: str
    revision: str
    dimension: int
    query_prefix: str
    passage_prefix: str
    files: dict[str, str]  # tên tệp -> sha256

    @property
    def key(self) -> str:
        """Định danh vector trong DB: đổi model, revision hay tiền xử lý thì phải seed lại."""
        return f"{self.repo}@{self.revision[:12]}"

    def directory(self, root: Path) -> Path:
        return root / self.repo.replace("/", "--") / self.revision


E5_SMALL = EmbeddingModel(
    repo="intfloat/multilingual-e5-small",
    revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
    dimension=384,
    query_prefix="query: ",
    passage_prefix="passage: ",
    files={
        "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
        "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
        "special_tokens_map.json": (
            "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7"
        ),
        "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    },
)


class ModelUnavailable(Exception):
    pass


def verify_model(model: EmbeddingModel, root: Path) -> Path:
    directory = model.directory(root)
    for name, expected in model.files.items():
        path = directory / name
        if not path.is_file():
            raise ModelUnavailable(f"thiếu tệp model {name}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ModelUnavailable(f"sai hash tệp model {name}")
    return directory


class Encoder:
    """Mean pooling theo attention mask rồi chuẩn hoá L2, đúng model card E5."""

    def __init__(self, model: EmbeddingModel, root: Path) -> None:
        directory = verify_model(model, root)
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise ModelUnavailable("môi trường không có torch/transformers") from error
        self.model = model
        self._torch: Any = torch
        # Đường dẫn local + local_files_only: không có lời gọi mạng nào lúc chạy.
        self._tokenizer: Any = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self._network: Any = AutoModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).eval()
        self._lock = threading.Lock()  # tokenizer nhanh không an toàn khi nhiều luồng cùng gọi

    def queries(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return self._encode([self.model.query_prefix + text for text in texts])

    def passages(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return self._encode([self.model.passage_prefix + text for text in texts])

    def _encode(self, texts: list[str]) -> NDArray[np.float32]:
        torch = self._torch
        rows = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(texts), 32):
                batch = self._tokenizer(
                    texts[start : start + 32],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                hidden = self._network(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                rows.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        result: NDArray[np.float32] = np.concatenate(rows).astype(np.float32)
        return result

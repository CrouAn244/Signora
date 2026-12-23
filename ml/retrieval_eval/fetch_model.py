"""Tải model embedding MỘT lần: python -m ml.retrieval_eval.fetch_model <thư mục models>.

Chỉ tải đúng tệp đã ghim ở revision đã ghim; tệp có sẵn đúng hash thì bỏ qua. Runtime không gọi
module này.
"""

import argparse
import hashlib
from pathlib import Path

import httpx

from ml.retrieval_eval.models import MODELS
from signora.retrieval.embedding import EmbeddingModel, verify_model


def fetch(model: EmbeddingModel, root: Path) -> Path:
    directory = model.directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in model.files.items():
        path = directory / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{name}"
        partial = path.with_name(name + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as file:
                for chunk in response.iter_bytes(1 << 20):
                    file.write(chunk)
        partial.replace(path)
    return verify_model(model, root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", choices=sorted(MODELS), default="e5-small")
    args = parser.parse_args()
    print(fetch(MODELS[args.model], args.root))


if __name__ == "__main__":
    main()

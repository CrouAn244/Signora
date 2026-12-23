"""Các model so sánh. API chỉ dùng e5-small (D8); model còn lại chỉ để đánh giá (SN-040)."""

from signora.retrieval.embedding import E5_SMALL, EmbeddingModel

MINILM = EmbeddingModel(
    repo="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    dimension=384,
    query_prefix="",
    passage_prefix="",
    files={
        "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
        "tokenizer_config.json": "5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b",
        "special_tokens_map.json": (
            "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d"
        ),
        "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
        "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    },
)

MODELS = {"e5-small": E5_SMALL, "minilm": MINILM}

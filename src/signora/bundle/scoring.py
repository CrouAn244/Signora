"""Điểm từ chối tính từ logits; train, đánh giá và suy luận dùng chung."""

from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import NDArray

ScoreRule = Literal["max_softmax", "margin"]
SCORE_RULES: tuple[ScoreRule, ...] = get_args(ScoreRule)


def class_scores(logits: NDArray[Any], rule: ScoreRule) -> NDArray[np.float64]:
    """[..., C] -> [..., C], cùng thứ tự với logits.

    margin: logit của lớp trừ logit lớn nhất trong các lớp còn lại; lớp đứng đầu có điểm
    top1 - top2, các lớp khác có điểm âm.
    """
    x = np.asarray(logits, dtype=np.float64)
    if rule == "max_softmax":
        shifted = np.exp(x - x.max(axis=-1, keepdims=True))
        softmax: NDArray[np.float64] = shifted / shifted.sum(axis=-1, keepdims=True)
        return softmax
    top2 = np.partition(x, -2, axis=-1)[..., -2:]
    best, second = top2[..., 1:], top2[..., :1]
    is_best = np.arange(x.shape[-1]) == x.argmax(axis=-1)[..., None]
    result: NDArray[np.float64] = np.where(is_best, x - second, x - best)
    return result

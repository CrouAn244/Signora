"""Ba mạng nhỏ nhận [N, C, F, 67] và trả logits. Cần torch; chỉ import khi nạp/huấn luyện mạng."""

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn

from signora.contracts.codec import NUM_POINTS
from signora.features.graph import adjacency


class _FrameEncoder(nn.Module):
    """Gộp mọi điểm của một frame thành vector; BatchNorm học thống kê trên train."""

    def __init__(self, channels: int, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(channels * NUM_POINTS)
        self.project = nn.Conv1d(channels * NUM_POINTS, width, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        n, c, f, v = x.shape
        flat = x.permute(0, 1, 3, 2).reshape(n, c * v, f)
        return self.drop(torch.relu(self.project(self.norm(flat))))  # type: ignore[no-any-return]


class GruNet(nn.Module):
    def __init__(self, channels: int, classes: int, width: int, layers: int, dropout: float):
        super().__init__()
        self.encoder = _FrameEncoder(channels, width, dropout)
        self.gru = nn.GRU(
            width,
            width,
            layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * width, classes)

    def forward(self, x: Tensor) -> Tensor:
        states, _ = self.gru(self.encoder(x).transpose(1, 2))
        pooled = torch.cat([states.mean(dim=1), states.amax(dim=1)], dim=1)
        return self.head(self.drop(pooled))  # type: ignore[no-any-return]


class _TcnBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(x + self.body(x))


class TcnNet(nn.Module):
    """Tích chập giãn hai phía (đoạn đã đủ nên không cần nhân quả); trường nhìn > 64 mẫu."""

    def __init__(self, channels: int, classes: int, width: int, layers: int, dropout: float):
        super().__init__()
        self.encoder = _FrameEncoder(channels, width, dropout)
        self.blocks = nn.Sequential(*(_TcnBlock(width, 2**i, dropout) for i in range(layers)))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, classes)

    def forward(self, x: Tensor) -> Tensor:
        h = self.blocks(self.encoder(x))
        return self.head(self.drop(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)))  # type: ignore[no-any-return]


class _GraphBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int, dropout: float) -> None:
        super().__init__()
        self.outputs = outputs
        self.register_buffer("graph", torch.from_numpy(adjacency()), persistent=False)
        self.importance = nn.Parameter(torch.ones(3, NUM_POINTS, NUM_POINTS))
        self.spatial = nn.Conv2d(inputs, 3 * outputs, 1, bias=False)
        self.norm = nn.BatchNorm2d(outputs)
        self.temporal = nn.Sequential(
            nn.Conv2d(outputs, outputs, (9, 1), (stride, 1), (4, 0), bias=False),
            nn.BatchNorm2d(outputs),
            nn.Dropout(dropout),
        )
        self.skip: nn.Module = (
            nn.Identity()
            if inputs == outputs and stride == 1
            else nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, (stride, 1), bias=False), nn.BatchNorm2d(outputs)
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        n, _, f, v = x.shape
        parts = self.spatial(x).view(n, 3, self.outputs, f, v)
        weights = self.graph * self.importance
        # nút nhận là hàng của ma trận kề
        mixed = sum(torch.matmul(parts[:, k], weights[k].T) for k in range(3))
        return torch.relu(self.temporal(torch.relu(self.norm(mixed))) + self.skip(x))


class StgcnNet(nn.Module):
    def __init__(self, channels: int, classes: int, width: int, layers: int, dropout: float):
        super().__init__()
        self.norm = nn.BatchNorm1d(channels * NUM_POINTS)
        blocks: list[nn.Module] = []
        current = channels
        for i in range(layers):
            deep = i >= layers // 2  # nửa sau gấp đôi kênh, giảm nửa thời gian một lần
            target = 2 * width if deep else width
            blocks.append(_GraphBlock(current, target, 2 if i == layers // 2 else 1, dropout))
            current = target
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(current, classes)

    def forward(self, x: Tensor) -> Tensor:
        n, c, f, v = x.shape
        flat = self.norm(x.permute(0, 1, 3, 2).reshape(n, c * v, f))
        h = self.blocks(flat.view(n, c, v, f).permute(0, 1, 3, 2))
        return self.head(self.drop(h.mean(dim=(2, 3))))  # type: ignore[no-any-return]


_NETWORKS: dict[str, Callable[..., nn.Module]] = {"gru": GruNet, "tcn": TcnNet, "stgcn": StgcnNet}


def build_network(kind: str, channels: int, classes: int, config: dict[str, Any]) -> nn.Module:
    """config: width, layers, dropout (cùng tên khoá ở configs/*.json và bundle.json)."""
    return _NETWORKS[kind](
        channels,
        classes,
        width=int(config["width"]),
        layers=int(config["layers"]),
        dropout=float(config["dropout"]),
    )

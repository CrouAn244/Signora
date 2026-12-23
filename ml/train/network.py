"""Vòng train chung cho GRU, TCN, ST-GCN: AMP, early stopping theo macro-F1, checkpoint/resume."""

import io
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cần trước khi khởi tạo CUDA

import torch
from torch import nn

from ml.eval.metrics import classification_report
from ml.train.augment import augment
from ml.train.clips import ClipSet
from ml.train.config import AugmentConfig, Budget, NetworkConfig
from ml.train.svm import with_invalid
from signora.bundle.networks import build_network
from signora.features import FeatureConfig, channel_count, network_channels

_EVAL_BATCH = 256


@dataclass(slots=True)
class NetworkFit:
    weights: bytes  # state_dict của epoch tốt nhất
    best_epoch: int  # số epoch đã học (đếm từ 1)
    best_macro_f1: float | None  # None khi không có validation (refit)
    epochs: int
    seconds: float
    peak_vram_mb: float | None
    parameters: int
    history: list[dict[str, float]] = field(default_factory=list)
    code_shas: list[str] = field(default_factory=list)  # mọi phiên bản mã đã học lượt này


def _learning_rate(budget: Budget, progress: float) -> float:
    """progress tính bằng epoch: khởi động tuyến tính rồi cosine về 0 ở max_epochs."""
    if progress < budget.warmup_epochs:
        return budget.learning_rate * progress / budget.warmup_epochs
    span = max(budget.max_epochs - budget.warmup_epochs, 1)
    done = min((progress - budget.warmup_epochs) / span, 1.0)
    return budget.learning_rate * 0.5 * (1 + math.cos(math.pi * done))


def _tensor(clips: ClipSet, features: FeatureConfig) -> torch.Tensor:
    return torch.from_numpy(network_channels(clips.points, clips.mask, clips.dt_s, features))


def network_logits(network: nn.Module, inputs: torch.Tensor, device: str) -> NDArray[np.float32]:
    """Suy luận float32 (không AMP) theo lô."""
    network.eval()
    with torch.inference_mode():
        parts = [network(chunk.to(device)).float().cpu() for chunk in inputs.split(_EVAL_BATCH)]
    result: NDArray[np.float32] = torch.cat(parts).numpy()
    return result


def _save(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _cpu_state(network: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}


def fit_network(
    kind: str,
    train: ClipSet,
    val: ClipSet | None,
    num_labels: int,
    *,
    features: FeatureConfig,
    network_config: NetworkConfig,
    budget: Budget,
    augmentation: AugmentConfig,
    seed: int,
    device: str,
    checkpoint: Path,
    fingerprint: str,
    code_sha: str = "",
    stop_epoch: int | None = None,
) -> NetworkFit:
    """val=None là lượt refit: chạy đúng stop_epoch epoch với cùng lịch học, không chọn gì thêm.

    Ngẫu nhiên của mỗi epoch chỉ phụ thuộc (seed, epoch) nên chạy tiếp từ checkpoint cho cùng kết
    quả với chạy liền. Checkpoint khác fingerprint bị từ chối; khác mã thì cảnh báo và ghi lại.
    """
    if val is None and stop_epoch is None:
        raise ValueError("refit cần stop_epoch")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    network = build_network(
        kind, channel_count(features), num_labels, network_config.model_dump()
    ).to(device)
    decay = [p for p in network.parameters() if p.ndim > 1]
    plain = [p for p in network.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": budget.weight_decay},
            {"params": plain, "weight_decay": 0.0},
        ],
        lr=budget.learning_rate,
    )
    labels = train.valid_labels
    counts = np.bincount(labels, minlength=num_labels)
    # Logit adjustment: cộng log tần suất lớp khi học để logits lúc suy luận không thiên lớp đông.
    prior = budget.prior_strength * np.log(np.maximum(counts, 1) / counts.sum())
    adjust = torch.from_numpy(prior.astype(np.float32)).to(device)
    loss_function = nn.CrossEntropyLoss(label_smoothing=budget.label_smoothing)
    val_inputs = None if val is None else _tensor(val, features).to(device)

    history: list[dict[str, float]] = []
    best_state, best_epoch, best_score = _cpu_state(network), 0, -1.0
    start_epoch, spent, peak = 0, 0.0, 0.0
    code_shas: list[str] = []
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError(f"checkpoint thuộc cấu hình hoặc dữ liệu khác: {checkpoint}")
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
        best_state, best_epoch = state["best_state"], state["best_epoch"]
        best_score, start_epoch = state["best_score"], state["epoch"]
        history, spent, peak = state["history"], state["seconds"], state["peak_vram_mb"]
        code_shas = state["code_shas"]
        if code_shas and code_sha not in code_shas:
            print(
                f"cảnh báo: {checkpoint.parent.name} học tiếp từ epoch {start_epoch} bằng mã "
                f"{code_sha}, các epoch trước học bằng {code_shas}",
                flush=True,
            )
    if code_sha not in code_shas:
        code_shas = [*code_shas, code_sha]

    last_epoch = budget.max_epochs if stop_epoch is None else stop_epoch
    steps = math.ceil(len(labels) / budget.batch_size)
    started = time.perf_counter()
    epoch = start_epoch
    while epoch < last_epoch and (val is None or epoch - best_epoch < budget.patience):
        rng = np.random.default_rng([seed, epoch])
        torch.manual_seed(int(rng.integers(2**62)))
        order = rng.permutation(len(labels))
        network.train()
        total, seen = 0.0, 0
        for step in range(steps):
            index = order[step * budget.batch_size : (step + 1) * budget.batch_size]
            if len(index) < 2 and steps > 1:
                continue  # BatchNorm không học được từ một mẫu
            lr = _learning_rate(budget, epoch + (step + 1) / steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            points, mask, dt = augment(
                train.points[index], train.mask[index], train.dt_s[index], augmentation, rng
            )
            x = torch.from_numpy(network_channels(points, mask, dt, features)).to(device)
            y = torch.from_numpy(labels[index]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                logits = network(x)
            loss = loss_function(logits.float() + adjust, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), budget.max_grad_norm)
            optimizer.step()
            total += float(loss.detach()) * len(index)
            seen += len(index)
        epoch += 1
        entry = {"epoch": float(epoch), "train_loss": total / seen}
        if not math.isfinite(entry["train_loss"]):
            raise FloatingPointError(f"loss không hữu hạn ở epoch {epoch}")
        if val is not None and val_inputs is not None:
            predicted = network_logits(network, val_inputs, device).argmax(axis=1)
            report = classification_report(
                val.labels, with_invalid(predicted.astype(np.int64), val.valid), num_labels
            )
            entry |= {"val_macro_f1": report.macro_f1, "val_top1": report.top1}
            improved = report.macro_f1 > best_score
            if improved:
                best_score = report.macro_f1
        else:
            improved = True
        if improved:
            best_state, best_epoch = _cpu_state(network), epoch
        history.append(entry)
        if cuda:
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
        _save(
            checkpoint,
            {
                "fingerprint": fingerprint,
                "network": network.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_state": best_state,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "epoch": epoch,
                "history": history,
                "seconds": spent + time.perf_counter() - started,
                "peak_vram_mb": peak,
                "code_shas": code_shas,
            },
        )
    buffer = io.BytesIO()
    torch.save(best_state, buffer)
    return NetworkFit(
        weights=buffer.getvalue(),
        best_epoch=best_epoch,
        best_macro_f1=None if val is None else best_score,
        epochs=epoch,
        seconds=spent + time.perf_counter() - started,
        peak_vram_mb=peak if cuda else None,
        parameters=sum(p.numel() for p in network.parameters()),
        history=history,
        code_shas=code_shas,
    )


def logits_from_weights(
    weights: bytes,
    kind: str,
    clips: ClipSet,
    num_labels: int,
    features: FeatureConfig,
    network_config: NetworkConfig,
) -> NDArray[np.float32]:
    """Chấm bằng CPU float32 đúng như bundle khi phục vụ."""
    network = build_network(kind, channel_count(features), num_labels, network_config.model_dump())
    network.load_state_dict(torch.load(io.BytesIO(weights), weights_only=True))
    if len(clips.points) == 0:
        return np.zeros((0, num_labels), dtype=np.float32)
    return network_logits(network, _tensor(clips, features), "cpu")

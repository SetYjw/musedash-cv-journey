"""断点续训 Checkpoint 保存与恢复工具。

保存内容：
- model_state_dict: 模型参数
- optimizer_state_dict: 优化器状态（恢复动量/二阶矩，防止续训震荡）
- scheduler_state_dict: 学习率调度器状态（可选）
- scaler_state_dict: AMP GradScaler 状态（可选）
- epoch: 已完成的轮数
- best_metric: 当前历史最佳评估指标
- class_names / config: 便于推理脚本自包含加载
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    scheduler: Any = None,
    scaler: Any = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """保存训练状态快照（先写临时文件再原子替换，降低 Colab 突然断连写坏文件的风险）。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config,
        "extra": extra or {},
    }
    torch.save(payload, tmp)
    tmp.replace(dst)
    return dst


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """恢复模型与训练器状态，返回包含 epoch 与 best_metric 的元数据字典。"""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint 不存在: {src.resolve()}")

    ckpt = torch.load(src, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return {
        "epoch": int(ckpt.get("epoch", 0)),
        "best_metric": float(ckpt.get("best_metric", -1.0)),
        "config": ckpt.get("config", {}),
        "extra": ckpt.get("extra", {}),
    }

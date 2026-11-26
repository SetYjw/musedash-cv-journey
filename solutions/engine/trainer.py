"""[参考实现] 单 Epoch 训练/验证循环、AMP 混合精度、混淆矩阵与错例导出。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.engine.evaluator import compute_classification_metrics
from src.engine.trainer import export_misclassified_samples
from src.interfaces import CLASS_NAMES


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    grad_clip_norm: float | None = 1.0,
) -> dict[str, float]:
    """执行一个 Epoch 的训练（完整参考版）。"""
    amp_enabled = bool(use_amp and device.type == "cuda")
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        batch_size = int(targets.size(0))
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    return {
        "train_loss": total_loss / max(total, 1),
        "train_acc": correct / max(total, 1),
    }


@torch.inference_mode()
def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...] = CLASS_NAMES,
    misclassified_dir: str | Path | None = None,
    max_misclassified: int = 24,
) -> dict[str, Any]:
    """执行一个 Epoch 的验证并计算混淆矩阵、宏平均 F1 与错例导出（完整参考版）。"""
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    misclassified: list[tuple[str, int, int, float]] = []

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)
        paths = batch[2] if len(batch) >= 3 else None

        logits = model(images)
        loss = criterion(logits, targets)

        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)

        batch_size = int(targets.size(0))
        total_loss += float(loss.item()) * batch_size
        total += batch_size

        t_list = targets.detach().cpu().tolist()
        p_list = preds.detach().cpu().tolist()
        c_list = confs.detach().cpu().tolist()
        y_true.extend(t_list)
        y_pred.extend(p_list)

        if paths is not None and len(misclassified) < max_misclassified:
            for p_str, t_id, p_id, conf in zip(paths, t_list, p_list, c_list, strict=False):
                if t_id != p_id and len(misclassified) < max_misclassified:
                    misclassified.append((str(p_str), int(t_id), int(p_id), float(conf)))

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=len(class_names),
        class_names=class_names,
    )

    exported = 0
    if misclassified_dir is not None and misclassified:
        exported = export_misclassified_samples(
            misclassified=misclassified,
            save_dir=misclassified_dir,
            class_names=class_names,
        )

    return {
        "val_loss": total_loss / max(total, 1),
        "val_acc": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class": metrics["per_class"],
        "misclassified_count": len(misclassified),
        "misclassified_exported": exported,
    }

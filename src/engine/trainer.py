"""[教学脚手架] 单 Epoch 训练/验证步进循环、AMP 混合精度与错例导出。

本文件学习目标：
1. 牢记 PyTorch 训练步进的“五步黄金法则”：
   `zero_grad -> forward -> loss -> backward -> step`
2. 深刻理解 `model.train()` 与 `model.eval()` + `torch.inference_mode()` 的区别（Dropout / BatchNorm 行为差异）。
3. 掌握 GPU 上自动混合精度训练（`torch.amp.autocast` + `GradScaler`），并兼容 CPU 自动降级。
4. 学会在验证阶段收集预测错例，保存成直观对比图供后续数据迭代。

自测方式（填完 TODO 后运行）：
    python -m src.engine.trainer
卡壳对照：
    solutions/engine/trainer.py
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.engine.evaluator import compute_classification_metrics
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
    """执行一个完整 Epoch 的训练，返回平均训练损失与训练准确率。

    张量维度提示：
    - images: (B, 3, H, W)
    - targets: (B,), dtype=torch.int64
    - logits: (B, 4)
    - loss: scalar Tensor ()
    """
    amp_enabled = bool(use_amp and device.type == "cuda")

    # TODO(Learner): 完成标准训练循环：
    #   1. 切换模型为训练模式：model.train()
    #   2. 初始化统计量：total_loss = 0.0, correct = 0, total = 0
    #   3. 遍历 loader（注意：每个 batch 可能是 (images, targets) 或 (images, targets, paths)，
    #      建议用 `images, targets = batch[0], batch[1]` 兼容两种情况）：
    #      a) 将 images, targets 搬运到 device（non_blocking=True）
    #      b) 清空上一步残留梯度：optimizer.zero_grad(set_to_none=True)
    #      c) 在 `with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):` 上下文中：
    #             logits = model(images)
    #             loss = criterion(logits, targets)
    #      d) 反向传播与参数更新：
    #         - 若 scaler is not None and amp_enabled：
    #             scaler.scale(loss).backward()
    #             若 grad_clip_norm: 先 scaler.unscale_(optimizer) 再 nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    #             scaler.step(optimizer)
    #             scaler.update()
    #         - 否则（CPU 或关闭 AMP）：
    #             loss.backward()
    #             若 grad_clip_norm: nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    #             optimizer.step()
    #      e) 累加本 batch 指标：
    #         batch_size = targets.size(0)
    #         total_loss += float(loss.item()) * batch_size
    #         preds = logits.argmax(dim=1)
    #         correct += int((preds == targets).sum().item())
    #         total += batch_size
    #   4. 返回 {"train_loss": total_loss / max(total, 1), "train_acc": correct / max(total, 1)}
    raise NotImplementedError("TODO(Learner): 请完成 train_one_epoch()")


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
    """执行一个完整 Epoch 的验证，返回 loss、acc、macro_f1、混淆矩阵，并可选导出错例图片。"""
    # TODO(Learner): 完成标准验证循环：
    #   1. 切换模型为评估模式：model.eval()
    #   2. 初始化 total_loss = 0.0, total = 0, y_true = [], y_pred = [], misclassified = []
    #   3. 遍历 loader：
    #      - 兼容 batch 长度为 2 或 3（当长度为 3 时，paths = batch[2]）
    #      - 将 images, targets 搬到 device
    #      - logits = model(images)
    #      - loss = criterion(logits, targets)
    #      - probs = torch.softmax(logits, dim=1)
    #      - confs, preds = probs.max(dim=1)
    #      - 累加 total_loss 与 total，并把 targets / preds 追加到 y_true / y_pred
    #      - 如果有 paths 且 len(misclassified) < max_misclassified：
    #        找出本 batch 中 pred != target 的样本，记录 (path, true_id, pred_id, conf)
    #   4. 调用 compute_classification_metrics(y_true, y_pred, num_classes=len(class_names), class_names=class_names)
    #   5. 若 misclassified_dir 不为 None 且 misclassified 非空，调用 export_misclassified_samples(...)
    #   6. 返回字典，至少包含：
    #      "val_loss", "val_acc", "val_macro_f1", "confusion_matrix", "per_class", "misclassified_count"
    raise NotImplementedError("TODO(Learner): 请完成 evaluate_one_epoch()")


def export_misclassified_samples(
    misclassified: list[tuple[str, int, int, float]],
    save_dir: str | Path,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> int:
    """将验证集预测错例复制到指定目录，文件名直观标出 `true_<真值>_pred_<预测>_conf_<置信度>`。"""
    dst_dir = Path(save_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    exported = 0
    for idx, (src_path, true_id, pred_id, conf) in enumerate(misclassified):
        src = Path(src_path)
        if not src.exists():
            continue
        t_name = class_names[true_id]
        p_name = class_names[pred_id]
        out_name = f"{idx:03d}_true-{t_name}_pred-{p_name}_conf-{conf:.2f}{src.suffix}"
        shutil.copy2(src, dst_dir / out_name)
        exported += 1
    return exported


def _self_test() -> None:
    from torch.utils.data import TensorDataset

    from solutions.models.simple_cnn import SimpleMuseDashCNN

    torch.manual_seed(0)
    x = torch.randn(16, 3, 64, 64)
    y = torch.randint(0, 4, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True)

    device = torch.device("cpu")
    model = SimpleMuseDashCNN(num_classes=4, base_channels=16)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    tr_metrics = train_one_epoch(model, loader, criterion, optimizer, device, use_amp=False)
    ev_metrics = evaluate_one_epoch(model, loader, criterion, device)

    assert "train_loss" in tr_metrics and "train_acc" in tr_metrics
    assert "val_loss" in ev_metrics and "val_macro_f1" in ev_metrics
    assert ev_metrics["confusion_matrix"].shape == (4, 4)
    print(f"[PASS] src/engine/trainer.py 自测通过！tr={tr_metrics}, val_f1={ev_metrics['val_macro_f1']:.3f}")


if __name__ == "__main__":
    _self_test()

"""[教学脚手架] 单 Epoch 训练/验证步进循环、AMP 混合精度与错例导出。

【它在全局中的角色】
- `scripts/train.py` 负责外部调度（读配置、建模型、存 Checkpoint、写日志），
  而“模型到底怎么看一批图、算误差、改权重、再在验证集上考试”全部发生在本文件的两个函数里。

【先看懂主线，再理解加速件（AMP）】
1. 训练主线（和 Lab 02 完全一致的五步黄金法则）：
   `optimizer.zero_grad(set_to_none=True)` → `logits = model(images)` → `loss = criterion(logits, targets)`
   → `loss.backward()` → `optimizer.step()`
2. 为什么 GPU 上多了 `autocast` 和 `GradScaler`（AMP 混合精度）？
   - `autocast`：自动把卷积/矩阵乘放进 FP16 半精度算（RTX 4080 / T4 速度更快、显存更省），损失计算保持 FP32；
   - `GradScaler`：FP16 表示很小的梯度时容易直接下溢变成 `0`！`scaler.scale(loss)` 先把损失放大，反传完后再还原；
   - `scaler.unscale_(optimizer)`：梯度裁剪（`clip_grad_norm_`）必须在真实梯度尺度上做，所以裁剪前必须先还原缩放！
   - 当你在 CPU 调试或关闭 AMP 时，自动走普通 FP32 分支，逻辑完全等价。
3. 验证为什么既要 `model.eval()` 又要 `@torch.inference_mode()`？
   - `model.eval()` 冻结 Dropout 随机丢弃并让 BatchNorm 使用滑动统计值；
   - `@torch.inference_mode()` 关闭计算图与梯度追踪（省显存、提速），但单独用它**不会**关闭 Dropout！二者缺一不可。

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
    # 仅在 CUDA 设备且开启 use_amp 时启用混合精度（CPU 自动走普通 FP32）
    amp_enabled = bool(use_amp and device.type == "cuda")

    # TODO(Learner): 完成标准训练循环：
    #   1. 切换模型为训练模式：model.train()
    #   2. 初始化统计量：total_loss = 0.0, correct = 0, total = 0
    #   3. 遍历 loader（用 images, targets = batch[0], batch[1] 兼容 2 元组或 3 元组 batch）：
    #      a) 搬运到目标设备：images = images.to(device, non_blocking=True)（targets 同理）
    #      b) 清空上一步残留梯度：optimizer.zero_grad(set_to_none=True)
    #         （set_to_none=True 比置零少一次显存写操作，效果等价）
    #      c) 在 `with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):` 内前向算损失：
    #             logits = model(images)
    #             loss = criterion(logits, targets)
    #      d) 反向传播与参数更新：
    #         - 若 scaler is not None and amp_enabled（CUDA AMP 路径）：
    #             scaler.scale(loss).backward()
    #             若 grad_clip_norm and grad_clip_norm > 0：
    #                 先 scaler.unscale_(optimizer) 再 nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    #             scaler.step(optimizer)
    #             scaler.update()
    #         - 否则（CPU 或未传 scaler 的普通路径）：
    #             loss.backward()
    #             若 grad_clip_norm and grad_clip_norm > 0:
    #                 nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    #             optimizer.step()
    #      e) 按样本数加权累计批指标（避免最后一个不足 batch_size 的小批次权重偏大）：
    #         batch_size = int(targets.size(0))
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
    #      - images = batch[0].to(device, non_blocking=True)
    #      - targets = batch[1].to(device, non_blocking=True)
    #      - paths = batch[2] if len(batch) >= 3 else None
    #      - logits = model(images)
    #      - loss = criterion(logits, targets)   # 交叉熵始终吃原始 logits！
    #      - probs = torch.softmax(logits, dim=1)  # 仅为了拿到直观的 [0, 1] 置信度供错例命名
    #      - confs, preds = probs.max(dim=1)
    #      - 累加 total_loss += float(loss.item()) * batch_size 与 total += batch_size
    #      - 将 targets / preds 追加到 y_true / y_pred（先 .detach().cpu().tolist()）
    #      - 若 paths 不为 None 且 len(misclassified) < max_misclassified：
    #        收集 pred != target 的样本 (str(path), int(true_id), int(pred_id), float(conf))
    #   4. 调用 compute_classification_metrics(y_true, y_pred, num_classes=len(class_names), class_names=class_names)
    #   5. 若 misclassified_dir 不为 None 且 misclassified 非空，调用 export_misclassified_samples(...)
    #   6. 返回字典，包含：
    #      "val_loss", "val_acc", "val_macro_f1", "confusion_matrix", "per_class",
    #      "misclassified_count", "misclassified_exported"
    raise NotImplementedError("TODO(Learner): 请完成 evaluate_one_epoch()")


def export_misclassified_samples(
    misclassified: list[tuple[str, int, int, float]],
    save_dir: str | Path,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> int:
    """将验证集预测错例复制到专用的错例输出目录（注意：会先清空该目录的旧错例）。"""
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # 1. 验证训练一步后模型权重确实发生了更新
    before_params = [p.detach().clone() for p in model.parameters()]
    tr_metrics = train_one_epoch(model, loader, criterion, optimizer, device, use_amp=False)
    changed = any(
        not torch.allclose(a, b) for a, b in zip(before_params, model.parameters(), strict=False)
    )
    assert changed, "train_one_epoch 后模型参数未变化！请检查是否漏了 backward() 或 optimizer.step()"

    # 2. 验证 evaluate_one_epoch 既不改权重，也不改 BatchNorm 的 running_mean
    after_train_params = [p.detach().clone() for p in model.parameters()]
    bn_means_before = [
        m.running_mean.detach().clone()
        for m in model.modules()
        if isinstance(m, nn.BatchNorm2d) and m.running_mean is not None
    ]
    ev_metrics = evaluate_one_epoch(model, loader, criterion, device)
    assert all(
        torch.allclose(a, b) for a, b in zip(after_train_params, model.parameters(), strict=False)
    ), "evaluate_one_epoch 不应修改模型参数！"
    bn_means_after = [
        m.running_mean.detach().clone()
        for m in model.modules()
        if isinstance(m, nn.BatchNorm2d) and m.running_mean is not None
    ]
    assert all(
        torch.allclose(a, b) for a, b in zip(bn_means_before, bn_means_after, strict=False)
    ), "evaluate_one_epoch 改变了 BatchNorm 统计量！请检查是否忘记调用 model.eval()"

    assert "train_loss" in tr_metrics and "train_acc" in tr_metrics
    assert "val_loss" in ev_metrics and "val_macro_f1" in ev_metrics
    assert ev_metrics["confusion_matrix"].shape == (4, 4)
    print(
        f"[PASS] src/engine/trainer.py 参数更新、eval 保护与指标自测全部通过！"
        f" tr_loss={tr_metrics['train_loss']:.3f}, val_f1={ev_metrics['val_macro_f1']:.3f}"
    )


if __name__ == "__main__":
    _self_test()

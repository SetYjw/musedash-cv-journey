"""V1 感知层推理实现、混淆矩阵绘图与单帧延迟基准测试工具。"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.interfaces import (
    CLASS_NAMES,
    BasePerception,
    LanePrediction,
    PerceptionResult,
    ROIBox,
)


class WindowClassifierPerception(BasePerception):
    """V1 固定判定窗 4 分类感知器（实现 BasePerception 接口）。

    工作流程：
    1. 从整帧 BGR 画面中裁剪出上轨与下轨两个固定 ROI 正方形；
    2. 转 RGB 并通过验证期预处理（Resize + ToTensor + Normalize）拼成一个 batch=2 的张量；
    3. 在 `torch.inference_mode()` 下一次前向推理同时输出上下两条轨道的 4 分类概率。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        transform: Callable[[Image.Image], torch.Tensor],
        upper_roi: ROIBox,
        lower_roi: ROIBox,
        device: str | torch.device = "cpu",
        class_names: tuple[str, ...] = CLASS_NAMES,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = transform
        self.upper_roi = upper_roi
        self.lower_roi = lower_roi
        self.class_names = class_names

    def _crop_to_tensor(self, frame_bgr: np.ndarray, roi: ROIBox) -> torch.Tensor:
        crop_bgr = roi.crop(frame_bgr)
        # BGR -> RGB，并交给 torchvision transform 预处理
        crop_rgb = crop_bgr[:, :, ::-1]
        pil_img = Image.fromarray(crop_rgb)
        return self.transform(pil_img)

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> PerceptionResult:
        t0 = time.perf_counter()

        upper_tensor = self._crop_to_tensor(frame_bgr, self.upper_roi)
        lower_tensor = self._crop_to_tensor(frame_bgr, self.lower_roi)
        # 将上下两轨拼成 Batch=2，只需一次 GPU Kernel 启动即可同时完成两轨推理
        batch = torch.stack([upper_tensor, lower_tensor], dim=0).to(self.device)

        logits = self.model(batch)  # Shape: (2, 4)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        upper_pred = self._to_lane_prediction(probs[0])
        lower_pred = self._to_lane_prediction(probs[1])
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return PerceptionResult(
            upper=upper_pred,
            lower=lower_pred,
            inference_ms=inference_ms,
        )

    def _to_lane_prediction(self, prob_vec: np.ndarray) -> LanePrediction:
        cls_id = int(np.argmax(prob_vec))
        return LanePrediction(
            class_id=cls_id,
            class_name=self.class_names[cls_id],
            confidence=float(prob_vec[cls_id]),
            probabilities=tuple(float(p) for p in prob_vec),
        )


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    num_classes: int = 4,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """计算总准确率、每类 Precision/Recall/F1、宏平均 F1 与混淆矩阵。"""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true_arr, y_pred_arr, strict=False):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float]] = {}
    f1_list: list[float] = []
    for idx in range(num_classes):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[class_names[idx]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        if support > 0:
            f1_list.append(f1)

    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str | Path,
    class_names: tuple[str, ...] = CLASS_NAMES,
    title: str = "Validation Confusion Matrix",
) -> Path:
    """绘制带样本数与行归一化比例的混淆矩阵图片（无 GUI 后端兼容 Colab）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dst = Path(save_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=140)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)
    return dst


@torch.inference_mode()
def benchmark_inference_latency(
    model: torch.nn.Module,
    image_size: int = 64,
    batch_size: int = 2,
    device: str | torch.device = "cpu",
    warmup_iters: int = 20,
    measure_iters: int = 100,
) -> dict[str, float]:
    """测量单次前向推理（默认 batch=2 对应上下两轨）的平均 / P50 / P95 耗时（毫秒）。"""
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=dev)

    for _ in range(warmup_iters):
        _ = model(dummy)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    latencies_ms: list[float] = []
    for _ in range(measure_iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps_equivalent": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }

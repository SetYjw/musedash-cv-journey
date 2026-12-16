"""[参考实现] Muse Dash V1 固定判定窗 4 分类自定义 Dataset 与类别权重计算。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.interfaces import CLASS_NAMES

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class MuseDashWindowDataset(Dataset):
    """按固定 4 类子目录组织的图像分类数据集（完整参考版）。"""

    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable[[Image.Image], Any] | None = None,
        class_names: tuple[str, ...] = CLASS_NAMES,
        return_path: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.class_names = tuple(class_names)
        self.class_to_id = {name: idx for idx, name in enumerate(self.class_names)}
        self.return_path = return_path

        self.samples: list[tuple[Path, int]] = []
        self.class_counts: list[int] = [0 for _ in self.class_names]

        self._scan_samples()

    def _scan_samples(self) -> None:
        if not self.root_dir.exists():
            raise FileNotFoundError(f"数据集目录不存在: {self.root_dir.resolve()}")

        for cls_name in self.class_names:
            cls_dir = self.root_dir / cls_name
            if not cls_dir.is_dir():
                continue
            label = self.class_to_id[cls_name]
            for file_path in sorted(cls_dir.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((file_path, label))
                    self.class_counts[label] += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as raw:
            img: Any = raw.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.return_path:
            return img, label, str(img_path)
        return img, label


def compute_class_weights(
    class_counts: list[int],
    power: float = 0.5,
) -> torch.Tensor:
    """平滑反频率类别权重计算（完整参考版）。"""
    counts = torch.tensor(class_counts, dtype=torch.float32)
    total = float(counts.sum().item())
    if total <= 0:
        return torch.ones_like(counts)

    weights = torch.zeros_like(counts)
    positive = counts > 0
    weights[positive] = torch.pow(total / counts[positive], float(power))

    mean_w = float(weights[positive].mean().item()) if bool(positive.any()) else 1.0
    if mean_w > 0:
        weights = weights / mean_w
    return weights

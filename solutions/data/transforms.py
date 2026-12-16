"""[参考实现] 训练期数据增强与验证/推理期预处理流水线。"""

from __future__ import annotations

from typing import Any

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    image_size: int = 64,
    aug_cfg: dict[str, Any] | None = None,
) -> transforms.Compose:
    """构建训练期增强与归一化流水线（完整参考版）。"""
    cfg = aug_cfg or {}
    enable = bool(cfg.get("enable", True))
    ops: list[Any] = [transforms.Resize((image_size, image_size))]

    if enable:
        cj = cfg.get("color_jitter") or {}
        if cj:
            ops.append(
                transforms.ColorJitter(
                    brightness=float(cj.get("brightness", 0.35)),
                    contrast=float(cj.get("contrast", 0.35)),
                    saturation=float(cj.get("saturation", 0.45)),
                    hue=float(cj.get("hue", 0.12)),
                )
            )
        aff = cfg.get("random_affine") or {}
        if aff:
            ops.append(
                transforms.RandomAffine(
                    degrees=float(aff.get("degrees", 0.0)),
                    translate=(
                        float(aff.get("translate_x", 0.08)),
                        float(aff.get("translate_y", 0.08)),
                    ),
                    scale=(
                        float(aff.get("scale_min", 0.94)),
                        float(aff.get("scale_max", 1.06)),
                    ),
                )
            )

    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    erasing_p = float(cfg.get("random_erasing_p", 0.0))
    if enable and erasing_p > 0.0:
        ops.append(transforms.RandomErasing(p=erasing_p, scale=(0.02, 0.12)))

    return transforms.Compose(ops)


def build_eval_transform(image_size: int = 64) -> transforms.Compose:
    """构建验证与实机推理期确定性预处理流水线（完整参考版）。"""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

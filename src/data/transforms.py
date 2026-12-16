"""[教学脚手架] 训练期数据增强（模拟 Fever 变色与位置微偏）与推理/验证期预处理。

【它在全局中的角色】
- 位于 `Dataset.__getitem__` 与模型输入之间，把原始 `PIL.Image (RGB, 0..255)` 转换成统一尺寸、
  数值分布稳定的 `float32 Tensor (3, H, W)`。
- 记住一条数据流边界（类型变化不能搞反顺序！）：
  `PIL RGB (0..255)` → `Resize / 颜色与仿射增强` → `ToTensor (float32 CHW, 0..1)` → `Normalize (按通道标准化)` → `RandomErasing`

【为什么这样写（3 个关键设计直觉）】
1. 训练要“故意折腾”图像，验证与实机推理必须“严格确定”：
   - Muse Dash 进 Fever 时画面会剧烈变色，加上 `ColorJitter` 相当于在训练时提前给模型看成百上千种配色；
   - 如果验证集也加随机增强，同一张验证图每轮都长不一样，验证集分数抖动你就分不清是模型变好了还是运气好。
2. 为什么不能乱加水平翻转（RandomHorizontalFlip）或大范围平移？
   - 音符在 Muse Dash 里永远从右往左飞，而且判定圈偏左；大幅平移可能把原本该按的音符移出窗口，导致“图变了但标签没改（造出脏数据）”。
3. 为什么 `RandomErasing` 必须放在 `Normalize` 之后？
   - 它只接受 Tensor（不能处理 PIL），而且放在标准化之后时默认填充值 `0.0` 恰好对应各通道的均值（中性色），不会引入突兀黑块。

自测方式（填完 TODO 后运行）：
    python -m src.data.transforms
卡壳对照：
    solutions/data/transforms.py
"""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from torchvision import transforms

# ImageNet 通道均值与标准差：
# 作用是把 RGB 三通道像素拉到均值为 0、方差约 1 附近，梯度更稳定，
# 且无缝兼容后续切换到 torchvision 预训练骨干（resnet18 / mobilenet_v3_small）。
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    image_size: int = 64,
    aug_cfg: dict[str, Any] | None = None,
) -> transforms.Compose:
    """构建训练期图像增强与归一化流水线。

    输入：PIL.Image (RGB, 任意尺寸，如 96x96)
    输出：torch.Tensor, Shape: (3, image_size, image_size), dtype=torch.float32
    """
    cfg = aug_cfg or {}
    enable = bool(cfg.get("enable", True))

    # TODO(Learner): 按以下顺序构建 ops 列表并返回 transforms.Compose(ops)：
    #   [阶段 A：PIL 图像操作]
    #   1. transforms.Resize((image_size, image_size))  # 统一成 64x64，保证同一个 Batch 内尺寸一致
    #   2. 若 enable 为 True：
    #      a) 若 cfg.get("color_jitter") 非空，加入 transforms.ColorJitter(brightness=..., contrast=..., saturation=..., hue=...)
    #      b) 若 cfg.get("random_affine") 非空，加入 transforms.RandomAffine(
    #             degrees=..., translate=(translate_x, translate_y), scale=(scale_min, scale_max)
    #         )
    #   [阶段 B：转 Tensor 并标准化]
    #   3. transforms.ToTensor()                        # (H,W,3) uint8 [0,255] -> (3,H,W) float32 [0.0, 1.0]
    #   4. transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    #   [阶段 C：Tensor 级随机遮挡]
    #   5. 若 enable 为 True 且 float(cfg.get("random_erasing_p", 0.0)) > 0：
    #      加入 transforms.RandomErasing(p=erasing_p, scale=(0.02, 0.12))
    raise NotImplementedError("TODO(Learner): 请完成 build_train_transform()")


def build_eval_transform(image_size: int = 64) -> transforms.Compose:
    """构建验证期与实机推理期预处理流水线（严格确定性，禁止任何随机增强！）。

    输入：PIL.Image (RGB)
    输出：torch.Tensor, Shape: (3, image_size, image_size), dtype=torch.float32
    """
    # TODO(Learner): 仅串联 Resize -> ToTensor -> Normalize，确保验证与本地 4080 实机看到完全一致的预处理分布
    raise NotImplementedError("TODO(Learner): 请完成 build_eval_transform()")


def _self_test() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    pil_img = Image.fromarray(rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8))

    train_tf = build_train_transform(
        image_size=64,
        aug_cfg={
            "enable": True,
            "color_jitter": {"brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "hue": 0.1},
            "random_affine": {
                "degrees": 0.0,
                "translate_x": 0.08,
                "translate_y": 0.08,
                "scale_min": 0.95,
                "scale_max": 1.05,
            },
            "random_erasing_p": 0.1,
        },
    )
    eval_tf = build_eval_transform(image_size=64)

    t_train = train_tf(pil_img)
    t_eval_1 = eval_tf(pil_img)
    t_eval_2 = eval_tf(pil_img)

    assert t_train.shape == (3, 64, 64) and t_train.dtype == torch.float32
    assert t_eval_1.shape == (3, 64, 64) and t_eval_1.dtype == torch.float32
    assert torch.allclose(t_eval_1, t_eval_2), "验证期预处理必须是确定性的，两次输出应完全一致！"

    # 用纯色图核对标准化公式：(pixel/255 - mean) / std，防止漏掉 ToTensor 或 Normalize
    const_rgb = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8))
    normed = eval_tf(const_rgb)
    for c in range(3):
        expected = (1.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        assert abs(float(normed[c, 0, 0]) - expected) < 1e-4, (
            f"通道 {c} 标准化结果不符：期望 {expected:.4f}，实际 {float(normed[c, 0, 0]):.4f}"
        )

    print("[PASS] src/data/transforms.py 维度、确定性与标准化数值自测全部通过！")


if __name__ == "__main__":
    _self_test()

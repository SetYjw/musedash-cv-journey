"""[教学脚手架] Muse Dash V1 轻量 4 分类 CNN 与可选预训练骨干封装。

本文件学习目标：
1. 亲手用 `nn.Conv2d -> nn.BatchNorm2d -> nn.ReLU -> nn.MaxPool2d` 搭建 3-4 层卷积特征提取器。
2. 理解 `nn.AdaptiveAvgPool2d((1, 1))` 如何把任意空间尺寸特征图压成固定维度，彻底告别手算 Flatten 维度报错。
3. 学会通过统一工厂函数 `build_model(model_cfg)` 在自研轻量 CNN 与 torchvision 骨干之间一键切换。

张量维度演进参考（假设输入 image_size=64, base_channels=32）：
- Input        : (B, 3,   64, 64)
- Stage 1 Conv : (B, 32,  32, 32)   # Conv(3->32, k=3, p=1) + BN + ReLU + MaxPool(2)
- Stage 2 Conv : (B, 64,  16, 16)   # Conv(32->64, k=3, p=1) + BN + ReLU + MaxPool(2)
- Stage 3 Conv : (B, 128, 8,  8)    # Conv(64->128, k=3, p=1) + BN + ReLU + MaxPool(2)
- Stage 4 Conv : (B, 256, 4,  4)    # Conv(128->256, k=3, p=1) + BN + ReLU + MaxPool(2)
- Global Pool  : (B, 256, 1,  1)    # AdaptiveAvgPool2d((1, 1))
- Flatten      : (B, 256)
- Classifier   : (B, 4)             # Dropout -> Linear(256, 4) 输出未经过 softmax 的 logits

自测方式（填完 TODO 后运行）：
    python -m src.models.simple_cnn
卡壳对照：
    solutions/models/simple_cnn.py
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """标准卷积积木块：Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # TODO(Learner): 定义 self.block = nn.Sequential(...)
        #   - nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        #     （后面紧跟 BatchNorm2d 时 Conv 的 bias 是冗余的，因此设 bias=False）
        #   - nn.BatchNorm2d(out_channels)
        #   - nn.ReLU(inplace=True)
        #   - nn.MaxPool2d(kernel_size=2, stride=2)
        raise NotImplementedError("TODO(Learner): 请完成 ConvBlock.__init__()")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape Hint: (B, in_c, H, W) -> (B, out_c, H//2, W//2)
        # TODO(Learner): 返回 self.block(x)
        raise NotImplementedError("TODO(Learner): 请完成 ConvBlock.forward()")


class SimpleMuseDashCNN(nn.Module):
    """V1 轻量 4 分类卷积神经网络（参数量 < 450K，RTX 4080 单帧推理 < 1ms）。"""

    def __init__(
        self,
        num_classes: int = 4,
        base_channels: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        # TODO(Learner):
        #   1. 用 4 个 ConvBlock 串联成 self.features = nn.Sequential(...)：
        #      3 -> c1 -> c2 -> c3 -> c4
        #   2. 定义全局平均池化 self.pool = nn.AdaptiveAvgPool2d((1, 1))
        #   3. 定义分类头 self.classifier = nn.Sequential(
        #          nn.Flatten(),
        #          nn.Dropout(p=dropout),
        #          nn.Linear(c4, num_classes),
        #      )
        raise NotImplementedError("TODO(Learner): 请完成 SimpleMuseDashCNN.__init__()")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，输出原始 logits（注意：不要在这里加 Softmax，因为 CrossEntropyLoss 内部自带 LogSoftmax！）。

        Shape Hint:
            输入 x: (B, 3, H, W)
            输出 logits: (B, num_classes)
        """
        # TODO(Learner): 依次通过 self.features -> self.pool -> self.classifier 并返回 logits
        raise NotImplementedError("TODO(Learner): 请完成 SimpleMuseDashCNN.forward()")


def build_model(model_cfg: dict[str, Any], num_classes: int = 4) -> nn.Module:
    """根据 YAML model 配置构建模型。

    支持：
    - simple_cnn: 本文件手搓轻量 CNN（默认）
    - resnet18: torchvision 预训练微调对照实验
    - mobilenet_v3_small: torchvision 极轻量移动端骨干
    """
    arch = str(model_cfg.get("arch", "simple_cnn")).lower().strip()
    pretrained = bool(model_cfg.get("pretrained", False))
    dropout = float(model_cfg.get("dropout", 0.25))
    base_channels = int(model_cfg.get("base_channels", 32))

    if arch == "simple_cnn":
        return SimpleMuseDashCNN(
            num_classes=num_classes,
            base_channels=base_channels,
            dropout=dropout,
        )

    # 以下为可选的 torchvision 预训练骨干（已写全，供你在学会手搓 CNN 后做迁移学习对比）
    from torchvision import models

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return net

    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net

    raise ValueError(f"不支持的模型架构 '{arch}'，可选: simple_cnn | resnet18 | mobilenet_v3_small")


def _self_test() -> None:
    model = SimpleMuseDashCNN(num_classes=4, base_channels=32, dropout=0.2)
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 4), f"期望输出形状 (2, 4)，实际 {tuple(logits.shape)}"
    # 验证自适应池化也能兼容 96x96 输入
    logits_96 = model(torch.randn(2, 3, 96, 96))
    assert logits_96.shape == (2, 4), f"期望兼容 96x96 输入，实际 {tuple(logits_96.shape)}"
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] src/models/simple_cnn.py 自测通过！模型参数量: {num_params:,}")


if __name__ == "__main__":
    _self_test()

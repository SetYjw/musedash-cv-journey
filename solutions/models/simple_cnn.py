"""[参考实现] Muse Dash V1 轻量 4 分类 CNN 与可选 torchvision 骨干封装。"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d（完整参考版）。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleMuseDashCNN(nn.Module):
    """V1 轻量 4 分类卷积神经网络（完整参考版）。"""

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

        self.features = nn.Sequential(
            ConvBlock(3, c1),
            ConvBlock(c1, c2),
            ConvBlock(c2, c3),
            ConvBlock(c3, c4),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat)
        return self.classifier(pooled)


def build_model(model_cfg: dict[str, Any], num_classes: int = 4) -> nn.Module:
    """根据配置构建模型（完整参考版）。"""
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

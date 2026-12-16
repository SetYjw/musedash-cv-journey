"""[教学脚手架] Muse Dash V1 轻量 4 分类 CNN 与可选预训练骨干封装。

【它在全局中的角色】
- 接收预处理好的判定窗张量 `(B, 3, 64, 64)`，输出 4 个未归一化的类别原始得分 `logits (B, 4)`：
  第 0/1/2/3 列分别对应 `empty / hit / gear / hold`。
- 整体结构分为清晰的三段，刚好接上 Lab 03：
  1. `self.features`（4 个 ConvBlock）：逐层提取颜色/边缘 → 局部纹理 → 音符/齿轮形状特征；
  2. `self.pool`（`AdaptiveAvgPool2d((1, 1))`）：把每个通道的 `4×4` 空间特征图压成 1 个全局代表值；
  3. `self.classifier`（`Flatten → Dropout → Linear`）：根据 256 个特征值投票打出 4 个类别得分。

【为什么这样写（2 个常见疑问先解惑）】
1. 为什么 `Conv2d` 后紧跟 `BatchNorm2d` 时要设 `bias=False`？
   - BatchNorm 会先减去该通道的均值，卷积加的常数偏置 `bias` 在减均值时会被直接消掉；而且 BN 自己带可学习的偏移参数 `beta`，留着卷积 bias 纯属冗余。
2. 为什么最后一层不加 `Softmax`？
   - 训练用的 `nn.CrossEntropyLoss()` 内部已经把 `LogSoftmax + NLLLoss` 合并计算（数值更稳定）；若模型再加 Softmax 会导致“概率再算一次 Softmax”，训练发散！推理需要概率时，由 `evaluator.py` 显式调用 `torch.softmax(logits, dim=-1)`。

张量维度演进参考（输入 image_size=64, base_channels=32）：
- Input        : (B, 3,   64, 64)
- Stage 1 输出 : (B, 32,  32, 32)   # Conv(3->32, k=3, p=1) 保持尺寸 + BN + ReLU + MaxPool(2) 减半
- Stage 2 输出 : (B, 64,  16, 16)
- Stage 3 输出 : (B, 128, 8,  8)
- Stage 4 输出 : (B, 256, 4,  4)
- Global Pool  : (B, 256, 1,  1)    # AdaptiveAvgPool2d((1, 1))
- Classifier   : (B, 4)             # Flatten -> Dropout -> Linear(256, 4)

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
        #   - nn.BatchNorm2d(out_channels)
        #   - nn.ReLU(inplace=True)
        #   - nn.MaxPool2d(kernel_size=2, stride=2)
        raise NotImplementedError("TODO(Learner): 请完成 ConvBlock.__init__()")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape Hint: (B, in_c, H, W) -> (B, out_c, H//2, W//2)
        # TODO(Learner): 返回 self.block(x)
        raise NotImplementedError("TODO(Learner): 请完成 ConvBlock.forward()")


class SimpleMuseDashCNN(nn.Module):
    """V1 轻量 4 分类卷积神经网络（4 层卷积 + 全局平均池化，轻巧快速）。"""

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
        """前向传播，输出未经过 Softmax 的原始 logits。

        Shape Hint:
            输入 x: (B, 3, H, W)
            输出 logits: (B, num_classes)
        """
        # TODO(Learner): 依次通过 self.features -> self.pool -> self.classifier 并返回 logits
        raise NotImplementedError("TODO(Learner): 请完成 SimpleMuseDashCNN.forward()")


def build_model(model_cfg: dict[str, Any], num_classes: int = 4) -> nn.Module:
    """根据 YAML model 配置构建模型。

    - simple_cnn: 本文件手搓轻量 CNN（默认，优先学懂这个！）
    - resnet18 / mobilenet_v3_small: 迁移学习对照实验（保留预训练特征提取器，仅替换最后输出头为 4 类）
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
    model.eval()
    with torch.inference_mode():
        x64 = torch.randn(2, 3, 64, 64)
        # 1. 先检查 4 层卷积+池化后的中间特征图尺寸，避免漏写池化被 AdaptiveAvgPool2d 掩盖
        feat = model.features(x64)
        assert feat.shape == (2, 256, 4, 4), (
            f"期望 features 输出 (2, 256, 4, 4)，实际 {tuple(feat.shape)}，请检查 4 个 ConvBlock 与 MaxPool2d"
        )
        # 2. 检查 64x64 与 96x96 最终 logits 输出形状
        logits64 = model(x64)
        logits96 = model(torch.randn(2, 3, 96, 96))
        assert logits64.shape == (2, 4), f"期望输出形状 (2, 4)，实际 {tuple(logits64.shape)}"
        assert logits96.shape == (2, 4), f"期望兼容 96x96 输入，实际 {tuple(logits96.shape)}"

    num_params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] src/models/simple_cnn.py 中间特征与输出维度自测通过！参数量: {num_params:,}")


if __name__ == "__main__":
    _self_test()

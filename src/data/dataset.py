"""[教学脚手架] Muse Dash V1 固定判定窗 4 分类自定义 Dataset 与类别权重计算。

【它在全局中的角色】
- 磁盘上放着几百张切片图片，神经网络只认数字张量。`Dataset` 就是“图片 → (张量, 类别编号)”的翻译器。
- `DataLoader` 会在训练时自动调用 `__len__` 和 `__getitem__`，把一张张图片拼成 Batch `(B, 3, 64, 64)`。

【为什么这样写（避开新手 3 个坑）】
1. 懒加载（Lazy Loading）：`__init__` 只扫描文件路径列表，不把所有图片一次读进内存，避免内存爆掉。
2. 固定类别映射（`CLASS_NAMES`）：模型输出 4 列得分，第 0/1/2/3 列分别固定代表 empty/hit/gear/hold。
   若依赖操作系统列目录的顺序，Windows 和 Linux 顺序不一致会导致“训练和推理类别错位”！
3. `return_path=True`：训练时不需要路径，但验证时传出文件路径，方便自动把猜错的图片复制到 `misclassified_best/` 复盘。

自测方式（填完 TODO 后运行）：
    python -m src.data.dataset
卡壳对照：
    solutions/data/dataset.py
概念速查：
    docs/05_PYTORCH_CONCEPT_MAP.md
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.interfaces import CLASS_NAMES, CLASS_TO_ID

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class MuseDashWindowDataset(Dataset):
    """按固定 4 类子目录组织的图像分类数据集。

    预期目录结构：
        root_dir/
        ├── empty/   -> label = 0
        ├── hit/     -> label = 1
        ├── gear/    -> label = 2
        └── hold/    -> label = 3
    """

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

        # samples 只存 (文件路径, 类别整数 ID)，真正取样本时再读图（省内存）
        self.samples: list[tuple[Path, int]] = []
        self.class_counts: list[int] = [0 for _ in self.class_names]

        self._scan_samples()

    def _scan_samples(self) -> None:
        """扫描 4 个类别子目录，填充 self.samples 与 self.class_counts。"""
        if not self.root_dir.exists():
            raise FileNotFoundError(f"数据集目录不存在: {self.root_dir.resolve()}")

        # TODO(Learner): 遍历 self.class_names，对每个类别名 cls_name：
        #   1. 拼接子目录 class_dir = self.root_dir / cls_name，若不存在则跳过（continue）
        #   2. 遍历 sorted(class_dir.iterdir())，筛选 is_file() 且后缀在 IMAGE_EXTENSIONS（忽略大小写）的文件
        #   3. 用 label = self.class_to_id[cls_name]，将 (img_path, label) 追加到 self.samples
        #   4. 更新 self.class_counts[label] += 1
        # 为什么用 sorted()？保证跨平台扫描顺序可复现，验证错例排查更容易对齐。
        raise NotImplementedError("TODO(Learner): 请完成 MuseDashWindowDataset._scan_samples()")

    def __len__(self) -> int:
        # DataLoader 需要靠 __len__ 知道总样本数，从而算出每个 Epoch 有多少个 Batch
        # TODO(Learner): 返回样本总数（int）
        raise NotImplementedError("TODO(Learner): 请完成 MuseDashWindowDataset.__len__()")

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        """按索引读取单张图像并应用 transform。

        输出契约：
        - 若 self.transform is None：返回 PIL.Image (RGB)
        - 若 self.transform 不为 None：返回变换后的 Tensor，Shape: (3, H, W), dtype=torch.float32
        - return_path=False -> (img, label_int)
        - return_path=True  -> (img, label_int, str(img_path))
        """
        # TODO(Learner):
        #   1. 从 self.samples[index] 取出 (img_path, label)
        #   2. 用 Image.open(img_path).convert("RGB") 打开图像
        #      为什么必须 .convert("RGB")？PNG 截图有时带透明通道 (RGBA, 4 通道)，
        #      不转 3 通道会在第一层 Conv2d(in_channels=3) 直接报维度错！
        #   3. 若 self.transform 不为 None，则 img = self.transform(img)
        #   4. 按 self.return_path 返回 (img, label) 或 (img, label, str(img_path))
        raise NotImplementedError("TODO(Learner): 请完成 MuseDashWindowDataset.__getitem__()")


def compute_class_weights(
    class_counts: list[int],
    power: float = 0.5,
) -> torch.Tensor:
    """根据各类样本数计算平滑反频率类别权重，传给 CrossEntropyLoss(weight=...)。

    【为什么需要类别权重？】
    - 游戏里 empty 往往占 50%~70%，gear 和 hold 只占 10% 左右。
    - 如果 4 类权重相等，模型偷懒全猜 empty 就能拿到很低的 Loss 和很高的总准确率，但实机会疯狂撞齿轮！
    - 权重表达的是各类样本对损失的**相对贡献**：样本越少的类别权重大，模型猜错一次“齿轮”付出的代价更高。

    【计算规则】
    1. 若总样本数为 0：直接返回全 1 向量 `torch.ones(len(class_counts), dtype=torch.float32)`。
    2. 对 count > 0 的类别：`raw_w[i] = (total / count[i]) ** power`
       - power=1.0：严格反比；power=0.5：平方根平滑（更柔和，不易梯度震荡）。
       - count == 0 的类别先保持 0.0，避免除以零。
    3. 按非零项均值缩放：`weights = weights / weights[positive].mean()`
       （注：默认 `CrossEntropyLoss(reduction="mean")` 本身会除以批内目标权重之和，
        所以整体常数缩放不会改变学习率尺度，这里归一化主要是让打印出来的权重围绕 1.0 直观易读。）

    预期输出：Shape: (num_classes,), dtype=torch.float32
    """
    # TODO(Learner): 实现上述平滑反频率权重计算并返回 float32 Tensor
    # Shape Hint: 输入 len=4 -> 输出 torch.Size([4]), dtype=torch.float32
    raise NotImplementedError("TODO(Learner): 请完成 compute_class_weights()")


def _self_test() -> None:
    """学习者填完 TODO 后可直接运行此自测（python -m src.data.dataset）。"""
    import tempfile

    import numpy as np
    from torchvision import transforms

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counts = {"empty": 6, "hit": 2, "gear": 1, "hold": 1}
        for cls_name, n in counts.items():
            d = root / cls_name
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
                img.save(d / f"{cls_name}_{i}.png")

        # 1. 无 transform 时应返回 RGB PIL 图像，且每张图的 label 必须严格匹配所在文件夹名
        ds_pil = MuseDashWindowDataset(root, transform=None, return_path=True)
        assert len(ds_pil) == 10, f"期望样本数 10，实际 {len(ds_pil)}"
        assert ds_pil.class_counts == [6, 2, 1, 1], f"类别计数不符: {ds_pil.class_counts}"
        for idx in range(len(ds_pil)):
            img, label, path_str = ds_pil[idx]
            parent_cls = Path(path_str).parent.name
            assert isinstance(img, Image.Image) and img.mode == "RGB"
            assert label == CLASS_TO_ID[parent_cls], (
                f"标签错位！文件 {path_str} 应为 {CLASS_TO_ID[parent_cls]} ({parent_cls})，实际 {label}"
            )

        # 2. 传入 transform 后应返回 (3, 32, 32) float32 张量
        ds_tensor = MuseDashWindowDataset(root, transform=transforms.ToTensor(), return_path=False)
        t_img, t_label = ds_tensor[0]
        assert isinstance(t_img, torch.Tensor) and t_img.shape == (3, 32, 32)
        assert t_label == 0

        # 3. 类别权重单调性与全零边界检查
        w = compute_class_weights(ds_pil.class_counts, power=0.5)
        assert w.shape == (4,) and w.dtype == torch.float32
        assert w[2] > w[1] > w[0], f"少数类权重应更大，实际: {w.tolist()}"
        assert abs(float(w.mean()) - 1.0) < 1e-4, f"权重均值应为 1.0，实际: {w.mean():.4f}"
        w_zero = compute_class_weights([0, 0, 0, 0], power=0.5)
        assert torch.allclose(w_zero, torch.ones(4)), f"全零计数应返回全 1，实际: {w_zero.tolist()}"

    print("[PASS] src/data/dataset.py 样本映射、返回类型与权重自测全部通过！")


if __name__ == "__main__":
    _self_test()

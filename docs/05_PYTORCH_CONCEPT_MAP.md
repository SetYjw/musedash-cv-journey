# PyTorch 核心直觉与本项目代码意图速查（CONCEPT MAP）

> **这页怎么用？**  
> 在写 `labs/` 或 `src/` 时，如果突然想问 **“这一行为什么必须这样写？不写会怎样？这个文件在整个项目里干嘛的？”**，花 30 秒翻这里即可——它让你不用在长篇 Notebook 里来回找解释。

---

## 一、10 个最容易“知其然不知其所以然”的 PyTorch 核心直觉

| # | 概念 / 写法 | 一句话直觉 | 为什么必须这样写（不这样写会怎样） | 项目位置 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `permute(0, 3, 1, 2)` vs `reshape` | 换维度顺序必须“转置轴”，不能硬重排内存 | 图像截图是 `(B, H, W, 3)`，CNN 要 `(B, 3, H, W)`。`permute` 保持每个像素的 RGB 归属不变；若误用 `reshape` 凑出相同形状，**不会报错但图像像素全乱套**！ | `labs/01` |
| **2** | 形状广播陷阱 `(N, 1)` vs `(N,)` | 损失计算两端形状必须严格一致 | 若预测是 `(128, 1)` 而标签是 `(128,)`，`y_pred - y_true` 会静默广播成 `(128, 128)` 矩阵，算出两两配对误差且代码还不报错！ | `labs/01` |
| **3** | `zero_grad()` 与 `with torch.no_grad():` | 梯度默认会累加；改参数不能记进计算图 | PyTorch 的 `backward()` 是把梯度 **`+=`** 到 `.grad`，不清零就会把上一轮历史梯度混进来；手写 `w -= lr * w.grad` 时不包 `no_grad()` 会报原地修改叶子张量错。 | `labs/01`, `src/engine/trainer.py` |
| **4** | `DataLoader` 的 `shuffle` | 训练要打乱，验证要固定顺序 | 训练 `shuffle=True` 打破样本顺序相关性，防模型记顺序；验证 `shuffle=False` 让每次评估都按固定顺序遍历，方便**复现错例编号与逐张排查**。 | `labs/02`, `scripts/train.py` |
| **5** | `model.train()` vs `model.eval()` + `inference_mode()` | 两个开关管两件不同的事，验证缺一不可 | `eval()` 关闭 Dropout 随机丢弃、让 BatchNorm 用固定统计值；`inference_mode()` 关闭求导建图省显存。**只加 `inference_mode()` 不加 `eval()`，Dropout 仍在随机丢神经元，BN 统计仍会被篡改！** | `labs/02`, `src/engine/trainer.py`, `src/engine/evaluator.py` |
| **6** | `CrossEntropyLoss` 吃原始 `logits` | 绝对不要在模型最后一层加 `Softmax` | `CrossEntropyLoss` 内部把 `LogSoftmax + NLLLoss` 融合计算，数值更稳；如果提前加了 Softmax，等于对概率又算一次 Softmax，梯度极弱。需要直观概率时仅在推理/错例导出用 `torch.softmax`。 | `labs/02`, `src/models/simple_cnn.py` |
| **7** | `Conv2d(bias=False) + BN + ReLU + MaxPool` | 提局部特征 → 稳分布 → 非线性 → 缩尺寸 | BN 第一步会减去通道均值，紧贴在它前面的卷积 `bias` 会被直接抵消（BN 自己带可学习偏移 `beta`），所以设 `bias=False`；`k=3, p=1` 保持高宽，尺寸减半全靠 `MaxPool(2)`。 | `labs/03`, `src/models/simple_cnn.py` |
| **8** | `AdaptiveAvgPool2d((1, 1))` | 不管前面剩 `4×4` 还是 `6×6`，每通道压成 1 个数 | 彻底解除 `Linear` 分类头对输入分辨率的死绑定（`64×64` 和 `96×96` 都能直接跑通）。代价是丢掉精细坐标位置——V1 固定判定窗分类正好不需要坐标，V2 目标检测时才会换成检测头。 | `labs/03`, `src/models/simple_cnn.py` |
| **9** | `ToTensor → Normalize → RandomErasing` | 类型分界：PIL 操作在前，Tensor 操作在后 | `ToTensor()` 把 `PIL uint8 [0,255]` 转成 `float32 CHW [0,1]`；`Normalize` 拉齐到均值为 0；`RandomErasing` 只能吃 Tensor，且放标准化后填 `0` 刚好是通道均值。**增强后不能破坏原标签**（所以 V1 不乱加水平翻转/大平移）。 | `src/data/transforms.py` |
| **10** | 按样本加权聚合 + AMP (`autocast` / `GradScaler` / `unscale_`) | 正确算均损；半精度提速不丢小梯度 | 最后一个 Batch 可能不满 64 张，所以用 `loss.item() * batch_size` 累加再除以总样本数。AMP 中 `autocast` 自动选 FP16 提速，`GradScaler` 放大损失防止小梯度下溢为 0，梯度裁剪前必须 `unscale_()` 回到真实尺度。 | `src/engine/trainer.py` |

---

## 二、一张表看懂本项目每个目录/文件的作用

读代码迷路时，对照这张“端到端数据流地图”就能立刻知道自己正在看哪一环：

```text
[1. 采集与数据准备 (V0)]         [2. 模型训练 (V1, 你亲手写核心)]          [3. 本地 4080 实机闭环 (V1)]
01_calibrate_roi.py (框判定窗)    src/data/dataset.py (读图+权重)           screen_capture.py (抓1280x720)
        ↓                                 ↓                                         ↓
03_slice_video.py (录屏抽切片)    src/data/transforms.py (Fever增强)        evaluator.py (WindowClassifierPerception)
        ↓                                 ↓                                         ↓
04_quick_labeler.py (0/1/2/3打标) src/models/simple_cnn.py (4分类CNN)       v1_rule_controller.py (防抖/长按/躲齿轮)
        ↓                                 ↓                                         ↓
05_pack_dataset.py (打dataset.zip) src/engine/trainer.py (训练/验证/错例)   input_driver.py (SendInput+F12急停)
                                          ↓                                         ↑
                                  scripts/train.py + colab_train_runner     scripts/run_ai.py (--dry-run先看再按)
```

- **全量写好的底座（不必手改，只需知道接口）**：[src/interfaces.py](../src/interfaces.py)、`src/utils/`、`src/io/`、`src/controller/`、`src/engine/evaluator.py`、`scripts/`。
- **你需要亲手填空掌握的核心（第 1–3 周主线）**：`labs/01~03` → [src/data/dataset.py](../src/data/dataset.py) → [src/data/transforms.py](../src/data/transforms.py) → [src/models/simple_cnn.py](../src/models/simple_cnn.py) → [src/engine/trainer.py](../src/engine/trainer.py)。
- **卡壳对照答案**：`solutions/` 下与每一份脚手架严格一一对应。

# 第 1–4 周：逐周手把手学习清单（LEARNING ROADMAP）

这份路线图按 **每周 6–10 小时** 设计，采用**“极简地基 → 阶梯式项目落地”**的策略：每个 CV / PyTorch 概念都不空讲公式，而是学完立刻写进 Muse Dash V1 项目里看到效果。

> **学习铁律**：遇到 `# TODO(Learner)` 时先自己思考并查文档写 15–20 分钟；每个脚手架文件底部都带了自测命令，跑出 `[PASS]` 表示当前代码检查通过，再用每周末的“过关自问清单”检验是否真正理解。如果对数据管线流向、对象持有关系或某一行“为什么这样写”感到混乱，可随时启动本地交互可视化台 `python scripts/viz_pipeline.py` 与 VS Code 并排对照，或翻阅 [docs/05_PYTORCH_CONCEPT_MAP.md](05_PYTORCH_CONCEPT_MAP.md)；实在卡壳再对照 `solutions/`。

---

## 第 1 周：PyTorch 核心直觉 + 最小训练闭环（标准数据集地基）

**本周目标**：彻底搞懂张量（Tensor）、自动求导（Autograd）、`Dataset / DataLoader`、训练与验证循环，彻底破除深度学习“黑盒恐惧”。

### 每日任务卡片

- **Day 1–2（约 3 小时）：手搓线性回归与反向传播**
  - 打开文件：`labs/01_tensor_and_autograd.ipynb`（推荐上传到 Google Colab 或在本地 VS Code Jupyter 运行）
  - 动手任务：填完 Notebook 中 3 个 `# TODO(Learner)` 并跑通紧随其后的 `assert` 自测单元：
    1. 张量轴置换（`permute`）、数值缩放与设备搬运（`to(device)`）；
    2. 不依赖 `nn.Linear`，纯手写前向计算、MSE 损失、`loss.backward()`、`with torch.no_grad():` 参数更新与 `grad.zero_()`；
    3. 改用 `nn.Linear` + `torch.optim.SGD` 重写同一逻辑，对比两者等价性。
  - 参考答案：`solutions/labs/01_tensor_and_autograd_solution.ipynb`

- **Day 3–4（约 3–4 小时）：跑通标准图像分类完整管线（Fashion-MNIST）**
  - 打开文件：`labs/02_mlp_mnist_pipeline.ipynb`
  - 动手任务：填完 Notebook 中的 `# TODO(Learner)`：
    1. 组装 `DataLoader`（理解 `batch_size` 与 `shuffle=True/False`）；
    2. 编写 2 层全连接分类网络（MLP）；
    3. 编写 `train_one_epoch` 与 `evaluate`，刻意制造一次“小数据过拟合”实验，亲眼观察 `train_loss` 下降但 `val_loss` 反弹的现象。
  - 参考答案：`solutions/labs/02_mlp_mnist_pipeline_solution.ipynb`

- **Day 5（约 1–2 小时）：把概念映射到 Muse Dash**
  - 通读 [src/interfaces.py](../src/interfaces.py)，理解为什么我们把 V1 拆成 `CaptureProvider`、`BasePerception`、`BaseController` 三层。

### 第 1 周过关自问清单（合上资料能用大白话回答即过关）

1. 为什么每个 Batch 反向传播前都必须调用 `optimizer.zero_grad()`？如果不调用会发生什么？
2. `model.train()` 和 `model.eval()` 到底改变了网络里哪两个层的行为？为什么验证和推理时还要加 `torch.inference_mode()`（或 `torch.no_grad()`）？
3. 为什么 `nn.CrossEntropyLoss()` 接收的是网络最后一层直接输出的 `logits`，而**不能**先过一层 `Softmax`？
4. 在图像张量 `(B, C, H, W)` 中，4 个字母分别代表什么？为什么 OpenCV 读进来的图片形状 `(H, W, 3)` 通道顺序是 BGR 而不是 RGB？

---

## 第 2 周：卷积神经网络（CNN）+ V0 本地采集与打标造数

**本周目标**：理解卷积如何提取局部纹理与形状特征；同步完成 Muse Dash V0 采集链路验证与首批 600–1000 张高质量切片造数。

### 每日任务卡片

- **Day 1–2（约 3 小时）：CNN 维度推导与特征图可视化**
  - 打开文件：`labs/03_cnn_cifar10_visual.ipynb`
  - 动手任务：
    1. 手动推导 `Conv2d(in_c, out_c, kernel_size=3, padding=1)` + `MaxPool2d(2)` 每一步输出的特征图尺寸；
    2. 填完 3 层轻量 CNN 的 `# TODO(Learner)`，在 CIFAR-10 上跑出基线准确率；
    3. 可视化 Stage 1 输出的特征激活图（Feature Map），直观感受卷积层对图像局部区域的响应分布。
  - 参考答案：`solutions/labs/03_cnn_cifar10_visual_solution.ipynb`

- **Day 3（约 2 小时）：V0 游戏设置 + ROI 标定 + I/O 链路测速**
  - 阅读文档：[docs/03_V0_DATA_COLLECTION_GUIDE.md](03_V0_DATA_COLLECTION_GUIDE.md)
  - 按指南在 Muse Dash 中锁定 **1280×720 窗口化、默认角色、无精灵、单主题 4–6 级曲目**。
  - 运行 `python scripts/01_calibrate_roi.py --config configs/v0_capture.yaml`，精准框住上下两个判定圈并按 `Enter` 保存。
  - 运行 `python scripts/02_test_io_latency.py --config configs/v0_capture.yaml`，确认截屏 FPS >= 60，并加 `--test-keys` 在记事本里验证底层按键生效。

- **Day 4–5（约 3 小时）：录屏、抽帧、极速打标与打包上云**
  - 录制 2–3 首不同节奏的 4–6 级歌曲（每首约 90–120 秒，保留 Fever 变色段）。
  - 依次运行：
    1. `python scripts/03_slice_video.py --video data/raw_videos/<你的视频>.mp4 --config configs/v0_capture.yaml`
    2. `python scripts/04_quick_labeler.py --input-dir data/unlabeled --output-dir data/labeled`（单手 `0/1/2/3/d/z`，目标累计标注 **600–1000 张**有效切片）
    3. `python scripts/05_pack_dataset.py --input-dir data/labeled --output-dir data/dataset --zip-path data/dataset.zip`
  - 将 `data/dataset.zip` 上传至 Google Drive 的 `MyDrive/musedash-cv-journey/datasets/dataset.zip`。

### 第 2 周过关自问清单

1. 一张 `(B, 3, 64, 64)` 的切片经过 4 次 `Conv(k=3, p=1) + MaxPool(2)` 后，特征图高宽变成了多少？
2. 为什么我们在 Muse Dash V1 中使用 `nn.AdaptiveAvgPool2d((1, 1))` 替代直接 `Flatten` 后接超大 `Linear`？
3. 为什么我们的标定窗大小选 `64×64` 或 `96×96` 而不是直接把 `1280×720` 整屏喂给 V1 分类器？

---

## 第 3 周：亲手实现 V1 PyTorch 核心模块 + 首次 Colab 云端训练

**本周目标**：把前两周在标准数据集上学到的知识，一行行亲手填进本仓库的 4 个核心模块，并用规范异步工作流在 Colab T4 GPU 上炼出第一版 V1 模型。

### 每日任务卡片

- **Day 1（约 2 小时）：自定义数据集与数据增强**
  - 填写脚手架 1：[src/data/dataset.py](../src/data/dataset.py)
    - 实现 `_scan_samples`、`__len__`、`__getitem__`、`compute_class_weights`
    - 终端自测：`python -m src.data.dataset`（看到 `[PASS]` 过关；参考：`solutions/data/dataset.py`）
  - 填写脚手架 2：[src/data/transforms.py](../src/data/transforms.py)
    - 实现 `build_train_transform`（含模拟 Fever 的 `ColorJitter` 与位置微偏 `RandomAffine`）和确定性的 `build_eval_transform`
    - 终端自测：`python -m src.data.transforms`（看到 `[PASS]` 过关；参考：`solutions/data/transforms.py`）

- **Day 2（约 2 小时）：手搓轻量 4 分类 CNN 与训练引擎**
  - 填写脚手架 3：[src/models/simple_cnn.py](../src/models/simple_cnn.py)
    - 实现 `ConvBlock` 与 `SimpleMuseDashCNN`
    - 终端自测：`python -m src.models.simple_cnn`（参考：`solutions/models/simple_cnn.py`）
  - 填写脚手架 4：[src/engine/trainer.py](../src/engine/trainer.py)
    - 实现 `train_one_epoch`（含 AMP 混合精度）与 `evaluate_one_epoch`（含混淆矩阵与错例收集）
    - 终端自测：`python -m src.engine.trainer`（参考：`solutions/engine/trainer.py`）

- **Day 3（约 1 小时）：本地小样本冒烟验证 + 推送 GitHub**
  - 在本地用 2 个 Epoch 跑一次小冒烟，确认没有维度或路径报错：
    ```powershell
    python scripts/train.py --config configs/v1_train.yaml --epochs 2 --output-dir checkpoints/local_smoke
    ```
  - 确认通过后 `git add src/ && git commit -m "feat: implement V1 dataset, transforms, CNN, and trainer" && git push`。

- **Day 4–5（约 3 小时）：Google Colab 正式云端训练**
  - 阅读操作手册：[docs/02_COLAB_REMOTE_WORKFLOW.md](02_COLAB_REMOTE_WORKFLOW.md)
  - 打开 `notebooks/colab_train_runner.ipynb`，走完完整云端 7 步流程，在 W&B / SwanLab 看板上观察 30 Epoch 的训练曲线。
  - 将同步回 Google Drive 的 `best.pth`、`confusion_matrix_best.png` 与 `misclassified_best/` 下载到本地。

### 第 3 周过关自问清单

1. 当 `empty` 占了 65% 的样本时，如果一个傻瓜模型全部预测 `empty`，它的总准确率是多少？为什么我们必须改看 **Macro-F1** 和 **混淆矩阵**？
2. 为什么我们在 Muse Dash 数据增强里加了强 `ColorJitter` 和微平移，却**刻意不加** `RandomHorizontalFlip`（水平翻转）或大角度旋转？
3. 为什么 Colab 训练时必须先把 Drive 里的 `dataset.zip` 拷贝到 `/content/data/` 解压再读，而不能直接让 `DataLoader` 读取 Drive 里的碎图片？

---

## 第 4 周：错例复盘、数据迭代与 RTX 4080 实机打歌原型

**本周目标**：用数据驱动的方法把模型从“能跑”迭代到“能打完一首 4–6 级歌曲”，完成 V1 实机闭环。

### 每日任务卡片

- **Day 1–2（约 2–3 小时）：模型诊断与针对性迭代（第 2 轮云端训练）**
  - 阅读排错手册：[docs/04_DEBUG_AND_ITERATION.md](04_DEBUG_AND_ITERATION.md)
  - 逐张检查 `misclassified_best/` 里的错例图片与 `confusion_matrix_best.png`：
    - 是不是 Fever 变色时把 `hit` 看成了 `empty`？→ 补充 100 张 Fever 段切片或增大 `ColorJitter`。
    - 是不是 `gear` 被误判为 `hit` 导致撞齿轮扣血？→ 重点补充齿轮切片，并检查 `class_weight_power`。
  - 还可以把 `configs/v1_train.yaml` 中的 `model.arch` 改为 `resnet18`（`pretrained: true`），做一次“自研小 CNN vs 预训练 ResNet18 迁移学习”对照实验，在 W&B 看板上横向对比曲线！

- **Day 3（约 2 小时）：本地 RTX 4080 `--dry-run` 视觉与时机联调**
  - 先**严禁直接真按键**！运行安全观察模式：
    ```powershell
    python scripts/run_ai.py --capture-config configs/v0_capture.yaml --train-config configs/v1_train.yaml --checkpoint checkpoints/v1_baseline/best.pth --dry-run
    ```
  - 开一首 4 级歌自己玩或观看录像，盯着小窗口确认：
    1. 上下两轨预测类别和置信度是否准确稳定？
    2. 单帧推理耗时（`Inf`）是否在 RTX 4080 上稳定 < 3ms？

- **Day 4–5（约 2–3 小时）：开启实机打歌与参数微调**
  - 确认急停键（默认 `F12`）牢记在心，去掉 `--dry-run` 正式试跑：
    ```powershell
    python scripts/run_ai.py --capture-config configs/v0_capture.yaml --train-config configs/v1_train.yaml --checkpoint checkpoints/v1_baseline/best.pth
    ```
  - 根据实机表现按 [docs/04_DEBUG_AND_ITERATION.md](04_DEBUG_AND_ITERATION.md) 微调 ROI 左右偏移（解决早按/晚按）以及 `configs/v0_capture.yaml` 中的 `hit_cooldown_ms` / `hold_release_grace_frames`。
  - **恭喜达成 V1 里程碑**：录一段 AI 自己打完一首 4–6 级歌的视频留念！

### 第 4 周过关自问清单

1. 当实机运行时 AI 总是“按晚了半拍（Miss 或 Good 偏晚）”，这是模型分类错误还是 ROI 位置偏左？应该怎么调？
2. 当一个长按音符中途被 AI 提前松手断连，应该优先检查哪两个参数或模块？
3. 回顾这 4 周的 V1 原型，固定判定窗分类方案的天花板在哪里？为什么 V2 需要升级为“全轨道目标检测 + TTI 运动学状态机”？

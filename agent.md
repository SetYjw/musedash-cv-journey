# 项目与学习基础设施搭建方案稿：PyTorch CV 从零入门 × Muse Dash AI（V1）

> **致执行 Agent（Antigravity）**：请将本文档作为项目初始化与基础设施建设的唯一权威规格书。你的任务不是替用户“一口气做完一个黑盒 AI”，而是**搭建规范、可运行的工程基础设施与工具链，同时为用户生成手把手的新手入门引导与分阶段学习脚手架**，确保用户能从零掌握 PyTorch 计算机视觉与云端远程训练流程。

---

## 一、给 Antigravity 的执行原则与边界（Agent Directives）

在生成代码与文档时，必须严格区分「直接写全的基础设施」**与**「留给用户动手的学习核心」：

1. **基础设施全量实现（免去枯燥排障）**：目录结构、环境依赖清单、YAML 配置系统、Git/Colab 启动器、Google Drive 挂载与压缩包搬运脚本、W&B / SwanLab 监控接入模板、本地截屏与 ROI 标定可视化工具、按键注入封装、快捷键人工分拣打标小工具，全部由你直接写好并保证可运行。
2. **深度学习核心保留教学脚手架（防止黑盒化）**：
* 地基期实验（`labs/`）与 V1 的核心 PyTorch 模块（自定义 `Dataset`、轻量 CNN 结构、核心训练/验证步进循环）**不要直接写成黑盒成品**。
* 采用“骨架代码 + 详细中文注释 + `# TODO(Learner)` 练习槽 + 预期张量维度提示（Shape Hints）+ 单元测试校验”的形式，并在 `solutions/` 目录下提供一份参考实现供用户卡壳时对照。


3. **强制生成新手引导体系（核心交付物）**：必须按本文档第六节规格，在 `docs/` 下生成完整的中文零基础上手手册，覆盖环境配置、每日实操命令、概念直觉解释、自检清单与常见报错排错指南；每次执行完毕后，在终端/回复中给出“你今天要做的第一步到第三步”。
4. **严守范围边界**：不得擅自引入本文档明确归入 V2 的复杂模块（如 YOLO 检测、ONNX/TensorRT、多线程采集引擎、Colab SSH 内网穿透等）。

---

## 二、项目背景、硬件与双轨算力约定

* **用户画像**：具备 Python 与 C++ 基础，深度学习与 PyTorch 处于从零起步阶段；每周投入 6–10 小时，目标在第 4 周左右跑通 V1 实机打歌原型。
* **学习策略**：极简地基（前 1–2 周标准数据集手搓最小闭环）→ 阶梯式项目驱动（每学一个 CV 概念立即落地到 Muse Dash AI）；理论采用“实验驱动、够用即止”。
* **硬件与算力双轨分工**：
* **本地环境（Windows + RTX 4080 Laptop 独显）**：负责低延迟实机游戏推理、快速小实验调试、录屏抽帧与高 I/O 数据整理。V1 推理直接使用原生 PyTorch 权重（`.pth`）配合 `torch.inference_mode()`，不折腾导出格式。
* **云端环境（Google Colab 免费版 GPU/T4）**：刻意用于训练模型、演练工业界通用的远程开发流。


* **远程协同工作流（规范异步流）**：
* 本地 VS Code 编写模块化代码 → `git push` 到 GitHub → Colab 仅通过启动 Notebook 执行 `!git pull`、挂载 Drive、将数据集 `.zip` 拷贝至 `/content/` 解压（规避 Drive 碎文件 I/O 瓶颈）、启动 `train.py`、定期保存 Checkpoint 回 Drive，并通过 **Weights & Biases（W&B）或 SwanLab** 远程实时查看 Loss、准确率与混淆矩阵。
* **禁止**配置易触发风控断连的 Colab SSH 内网穿透。



---

## 三、V1 范围锁定与 V1 → V2 演进接口预留

### 1. V1 核心业务定义

* **视觉任务形态**：上下双轨**固定判定窗 4 分类**（每条轨道在判定点前方截取一个固定正方形 ROI 窗口，共用或分轨送入轻量 CNN 分类）。
* **类别定义（固定映射）**：
* `0`: `empty`（空窗/纯背景）
* `1`: `hit`（普通击打目标，含连打头）
* `2`: `gear`（齿轮障碍，地面齿轮触发上轨躲避/空中齿轮触发下轨躲避）
* `3`: `hold`（长按音符）


* **数据集策略**：录屏抽帧 + 人工快速分文件夹（600–1000 张初始切片）+ 训练期数据增强（亮度、色彩抖动、轻微平移，模拟 Fever 变色与位置微偏），重点演练类别极度不平衡（`empty` 远多于音符）的处理。
* **游戏环境控制变量**：锁定 **1280×720 窗口化**、固定单一默认角色、**不携带精灵**、单一高对比度主题、4–6 级普通谱面；保留 Fever 变色作为首版抗干扰考验。

### 2. V1 明确不做项（Anti-Scope-Creep）

* 跨主题怪物换皮泛化、幽灵怪隐身追踪、变速谱（SV）与 8–10+ 高难谱。
* 全轨道目标检测（YOLO 等）、帧间运动学速度估计与撞击时间（TTI）调度器、合成数据自动拼图管线。
* ONNX Runtime / TensorRT 加速导出与 FP16/INT8 量化部署。
* 采集 / 推理 / 按键的多线程解耦与极致毫秒级系统调优（V0 本地交互层开发严格控制在极简够用，确保 75% 以上精力留给 CV 学习）。

### 3. 为 V2 预留的抽象接口边界

即便 V1 逻辑极简，代码中也必须按以下三层解耦，确保 V2 升级为“全轨道目标检测 + TTI 状态机”时无需推倒重来：

* **`CaptureProvider`（采集层）**：统一输出 `(frame, timestamp_ms)`。
* **`BasePerception`（感知层）**：统一接口 `predict(frame) -> PerceptionResult`。V1 实现 `WindowClassifierPerception`（输出上下轨 4 分类概率）；V2 可无缝替换为 `TrackDetectorPerception`（输出目标框与坐标）。
* **`BaseController`（控制决策层）**：统一接口 `decide(perception_result, timestamp_ms) -> KeyActions`。V1 实现基础防抖与长按/躲齿轮规则；V2 可替换为 TTI 运动学状态机。

---

## 四、目标仓库目录结构（Infrastructure Blueprint）

请 Antigravity 按如下结构初始化项目仓库（标注 `[全量实现]` 的由你直接完成；标注 `[教学脚手架]` 的保留引导式 `# TODO(Learner)` 并在 `solutions/` 提供参考版）：

```text
musedash-cv-journey/
├── README.md                          # [全量实现] 项目总览、架构图（文字/表格）与快速入口索引
├── pyproject.toml                     # [全量实现] 项目元数据与统一代码规范配置
├── requirements-local.txt             # [全量实现] Windows 本地依赖（截屏、按键、OpenCV、PyTorch CUDA 安装指引）
├── requirements-colab.txt             # [全量实现] Colab 轻量增量依赖（wandb/swanlab、pyyaml、scikit-learn 等）
├── .gitignore                         # [全量实现] 忽略原始录屏、data/ 图像、checkpoints/、.env、wandb/ 等大文件与密钥
├── configs/
│   ├── v0_capture.yaml                # [全量实现] 1280x720 窗口名、上下判定窗 ROI 像素坐标、截屏帧率、紧急停止键
│   └── v1_train.yaml                  # [全量实现] 模型类型、超参数、类别权重、增强开关、Checkpoint 与 W&B/SwanLab 配置
├── docs/                              # [全量实现 - 核心交付] 新手零基础手把手引导文档体系（详见第六节）
│   ├── 00_START_HERE.md
│   ├── 01_LEARNING_ROADMAP.md
│   ├── 02_COLAB_REMOTE_WORKFLOW.md
│   ├── 03_V0_DATA_COLLECTION_GUIDE.md
│   └── 04_DEBUG_AND_ITERATION.md
├── labs/                              # [教学脚手架] 第 1-2 周 Colab 零基础 PyTorch 递进实验
│   ├── 01_tensor_and_autograd.ipynb   # 手写前向/损失/反传/梯度更新，对比 torch.nn
│   ├── 02_mlp_mnist_pipeline.ipynb    # Dataset/DataLoader、train/eval 模式与过拟合诊断
│   └── 03_cnn_cifar10_visual.ipynb    # 卷积维度推导、特征图可视化与轻量 CNN 基线
├── notebooks/
│   └── colab_train_runner.ipynb       # [全量实现] 标准云端训练启动器（Mount Drive -> git pull -> 拷zip解压 -> 跑train.py）
├── src/
│   ├── __init__.py
│   ├── interfaces.py                  # [全量实现] V1/V2 通用数据结构与三层抽象基类
│   ├── utils/
│   │   ├── config.py                  # [全量实现] YAML 配置读取与校验
│   │   ├── logger.py                  # [全量实现] 统一封装本地日志与 W&B/SwanLab 远程上报（支持离线降级）
│   │   └── checkpoint.py              # [全量实现] 断点续训保存/恢复（model、optimizer、epoch、best_metric）
│   ├── io/
│   │   ├── screen_capture.py          # [全量实现] Windows 局部窗口低延迟截屏封装（如 mss / dxcam，带清晰备选说明）
│   │   └── input_driver.py            # [全量实现] Windows 底层按键注入封装（支持按下/抬起/长按与全局紧急停止键）
│   ├── data/
│   │   ├── dataset.py                 # [教学脚手架] 4 分类自定义 Dataset、目录加载与类别权重计算
│   │   └── transforms.py              # [教学脚手架] 训练期数据增强（含模拟 Fever 色彩抖动）与推理期预处理
│   ├── models/
│   │   └── simple_cnn.py              # [教学脚手架] V1 轻量 4 分类 CNN 与可选 torchvision 预训练微调封装
│   ├── engine/
│   │   ├── trainer.py                 # [教学脚手架] 单 Epoch 训练/验证循环、AMP 混合精度、混淆矩阵生成与错例导出
│   │   └── evaluator.py               # [全量实现] 推理耗时基准测试与混淆矩阵绘图工具
│   └── controller/
│       └── v1_rule_controller.py      # [全量实现] V1 固定窗 4 分类防抖、齿轮切轨、长按维持状态逻辑
├── scripts/
│   ├── 01_calibrate_roi.py            # [全量实现] 交互式 ROI 标定工具（实时预览游戏画面，框选/微调上下判定窗并写入 yaml）
│   ├── 02_test_io_latency.py          # [全量实现] V0 物理链路验通脚本（测截屏 FPS、延迟与模拟按键响应）
│   ├── 03_slice_video.py              # [全量实现] 录屏自动按帧间隔裁剪上下判定窗切片到待标注目录
│   ├── 04_quick_labeler.py            # [全量实现] 极速键盘分拣工具（弹窗看切片，按 0/1/2/3/退格/跳过 自动归入类别文件夹）
│   ├── 05_pack_dataset.py             # [全量实现] 检查类别分布、按比例划分 train/val 并打成单一 dataset.zip 供上传 Drive
│   ├── train.py                       # [全量实现] CLI 训练入口（供本地调试与 Colab `!python scripts/train.py` 统一调用）
│   └── run_ai.py                      # [全量实现] V1 本地 4080 实机推理主程序（支持 --dry-run 仅看预测不按键模式）
├── solutions/                         # [全量实现] 与教学脚手架一一对应的完整参考实现（供用户卡壳对照）
└── tests/
    └── test_smoke.py                  # [全量实现] 冒烟测试（假张量跑通接口契约、配置解析、数据集打包与 Dry-run 推理）

```

---

## 五、基础设施关键技术细节要求

1. **交互式标定与极速分拣工具（大幅降低 V0 摩擦）**：
* `scripts/01_calibrate_roi.py` 需提供直观的实时叠加预览窗口，清晰画出上下两个判定框（如 `64×64` 或 `96×96` 可配置），支持键盘方向键微调坐标并一键写回 `configs/v0_capture.yaml`。
* `scripts/04_quick_labeler.py` 必须支持单手按键分拣（`0=empty`, `1=hit`, `2=gear`, `3=hold`, `d=丢弃模糊帧`, `z=撤销上一张`, `q=保存进度退出`），实时显示当前 4 类已标注数量统计，支持断点续标。


2. **Colab 启动器的工程化避坑设计（`notebooks/colab_train_runner.ipynb`）**：
* 单元格按清晰顺序拆分为：1）检查 GPU (`!nvidia-smi`)；2）挂载 Google Drive；3）配置安全密钥（读取 Colab Secrets 中的 W&B / SwanLab API Key，严禁硬编码）；4）`!git clone` 或 `!git pull` 拉取最新代码；5）将 Drive 中的 `dataset.zip` 拷贝至本地临时盘 `/content/data/` 并解压；6）启动 `!python scripts/train.py --config configs/v1_train.yaml --resume`；7）自动将最佳权重 `best.pth` 与错例分析图同步回 Drive 指定目录。


3. **安全与可控的本地实机运行（`scripts/run_ai.py`）**：
* 必须内置 **`--dry-run` 模式**（实时截屏、跑 4080 模型推理并在独立小窗口叠加显示上下轨预测类别、置信度与单帧毫秒耗时，但不触发真实键盘按键），方便用户先确认视觉准确再放手让 AI 按键。
* 必须内置**全局一键急停热键**（如 `F12` 或 `ESC`），按下后立即释放所有按住的键并安全退出，防止长按状态卡死键盘。


4. **地基期实验设计（`labs/`）**：
* 每个 Notebook 顶部都需写明「本节核心目标」「你会掌握的 3 个 PyTorch 概念」「与后续 Muse Dash AI 的直接关联」。
* 每个 `# TODO(Learner)` 块后紧跟一个简短的 `assert` 自测单元，用户填对代码即可立刻看到“通过”反馈。



---

## 六、强制生成的“新手入手引导体系”（`docs/` 详细规格）

Antigravity 必须亲自编写以下 5 份高质量中文文档，语言通俗直观，杜绝只丢命令不解释原因的敷衍写法：

1. **`docs/00_START_HERE.md`（第 0 天：零基础启动总览）**
* 给出从零配置本地 Windows + RTX 4080 Python/PyTorch CUDA 环境的分步命令及验证方法（确认 `torch.cuda.is_available()` 为 `True` 且识别出 4080）。
* 指导如何创建 GitHub 仓库、绑定 Google Drive 目录、注册并获取 W&B 或 SwanLab 免费 Key 并存入 Colab Secrets。
* 明确告诉用户：**“第一天只看哪里、运行哪条命令、不需要关心哪些文件”**，消除面对整个仓库时的认知过载。


2. **`docs/01_LEARNING_ROADMAP.md`（第 1–4 周：逐周手把手学习清单）**
* 按 4 周（每周 6–10 小时）拆解为具体的学习里程碑与每日任务卡片。
* 明确标出每个阶段应打开哪个 `labs/` Notebook 或填写哪个 `src/` 里的 `# TODO(Learner)`，并附带 **“本阶段过关自问清单”**（例如：为什么必须调用 `optimizer.zero_grad()`？`model.eval()` 改变了什么？类别不平衡为什么不能只看总准确率？）。


3. **`docs/02_COLAB_REMOTE_WORKFLOW.md`（Colab 远程训练标准操作手册 SOP）**
* 用清晰的步骤流演示完整的云端迭代闭环：**本地 VS Code 改代码/调参数 → 本地小样本冒烟确认不报错 → `git push` → 打开 Colab 点选运行 → 手机/浏览器在 W&B 看曲线 → 遇断连如何无缝断点续训 → 下载 `best.pth` 回本地**。
* 专门列出新手高频踩坑对照表（如 Drive 断连丢文件、未开 GPU 导致白跑 CPU、未解压到 `/content/` 导致训练极慢）。


4. **`docs/03_V0_DATA_COLLECTION_GUIDE.md`（Muse Dash 录屏、标定与造数实战指南）**
* 详细列出 Muse Dash 游戏内的控制变量设置清单（1280×720 窗口化、角色/精灵关闭、推荐的高对比度单主题与 4–6 级选曲建议）。
* 指导运行 `01_calibrate_roi.py`、`02_test_io_latency.py`、`03_slice_video.py`、`04_quick_labeler.py`、`05_pack_dataset.py` 的完整链路。
* 给出清晰的**人工标注边界判定标准**（例如：怪物刚露头算 `empty` 还是 `hit`？长按中间段和尾段如何统一标为 `hold`？Fever 变色帧要不要保留？），并说明 600–1000 张切片的合理类别配比建议。


5. **`docs/04_DEBUG_AND_ITERATION.md`（模型诊断与实机调优排错手册）**
* 教新手看懂 Loss/Val Loss 曲线（判断欠拟合、过拟合、学习率过大/过小）。
* 教新手读懂 4 分类混淆矩阵（重点排查 `gear` 误判为 `hit` 或 `hold` 漏判），并利用导出的错例图片针对性补充数据或调整增强参数。
* 教新手用 `--dry-run` 区分“模型看错了（视觉问题）”**与**“模型看对了但按早/按晚了（ROI 位置或延迟 Offset 问题）”，给出系统化的排查决策树。



---

## 七、Antigravity 交付验收标准（Definition of Done）

在宣布基础设施搭建完成并交接给用户前，Antigravity 必须完成以下自检并在最终汇报中列出结果：

1. **结构完整**：第四节所有目录与文件均已创建，无空壳占位文档；教学脚手架与 `solutions/` 参考实现严格对应。
2. **冒烟测试通过**：执行 `pytest tests/test_smoke.py`（或等效自检脚本）全部通过，证明配置读取、`solutions/` 模型前向传播、接口契约、训练步进（CPU/GPU 兼容）与虚拟推理流程无语法或维度错误。
3. **教学引导清晰落地**：`docs/` 下 5 份中文引导文档内容详实、命令准确、无断链路径。
4. **交接指引输出**：完成搭建后，请向用户输出一份简明的“接手起步卡片”，明确告知：
* 当前已自动完成验证的项与需要用户本地手动安装的项（如 CUDA 版 PyTorch）；
* 用户接下来只需按顺序执行的**前 3 个具体动作**（从打开 `docs/00_START_HERE.md` 和运行第一个地基实验开始）。
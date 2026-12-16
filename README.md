# Muse Dash CV Journey (V1)

> **PyTorch 计算机视觉从零入门 × Muse Dash 双轨 AI（V1 固定判定窗 4 分类）**

这是一个为具备 Python / C++ 基础、但深度学习与 PyTorch 刚起步的学习者设计的**工程与学习一体化仓库**：
- **基础设施开箱即用**：截屏、按键、ROI 标定、极速分拣打标、数据打包、YAML 配置、W&B / SwanLab 监控、Colab 启动器、断点续训全部写好。
- **深度学习核心保留教学脚手架**：`labs/` 与 `src/` 中的 PyTorch 核心模块保留 `# TODO(Learner)` 与维度提示，让你亲手写出每一行关键张量与训练代码；卡壳时可随时对照 `solutions/` 中的完整参考版。
- **架构面向 V2 预留**：V1 采用极简双轨固定判定窗 4 分类（`empty / hit / gear / hold`），但代码已严格解耦为 `CaptureProvider -> BasePerception -> BaseController` 三层接口，未来升级 V2（目标检测 + TTI 状态机）无需推倒重来。

---

## 快速导航（新手请先看这里）

| 你现在处于哪个阶段？ | 立刻打开这份文档 |
| :--- | :--- |
| **第 0 天**：刚克隆仓库，不知从哪开始、还没装 CUDA PyTorch | [docs/00_START_HERE.md](docs/00_START_HERE.md) |
| **第 1–4 周**：按周学习 PyTorch 地基并逐步填完 `# TODO(Learner)` | [docs/01_LEARNING_ROADMAP.md](docs/01_LEARNING_ROADMAP.md) |
| **准备上云训练**：学习本地 VS Code + GitHub + Colab GPU + W&B/SwanLab 异步流 | [docs/02_COLAB_REMOTE_WORKFLOW.md](docs/02_COLAB_REMOTE_WORKFLOW.md) |
| **Git 不熟 / 想同时开多个实验**：提交、分支、工作树、后悔药，以及实验分支怎么交给 Colab 训练 | [docs/06_GIT_AND_WORKTREE_GUIDE.md](docs/06_GIT_AND_WORKTREE_GUIDE.md) |
| **准备采集 Muse Dash 数据**：游戏设置、ROI 标定、录屏抽帧、极速打标、打包 | [docs/03_V0_DATA_COLLECTION_GUIDE.md](docs/03_V0_DATA_COLLECTION_GUIDE.md) |
| **模型炼丹与实机排错**：看懂 Loss 曲线、混淆矩阵、用 `--dry-run` 诊断视觉与延迟 | [docs/04_DEBUG_AND_ITERATION.md](docs/04_DEBUG_AND_ITERATION.md) |
| **随时查“为什么这样写”**：10 个 PyTorch 核心直觉速查 + 项目代码数据流地图 | [docs/05_PYTORCH_CONCEPT_MAP.md](docs/05_PYTORCH_CONCEPT_MAP.md) |
| **交互式数据管线与对象解剖台**：与 VS Code 并排打开，实时同步你的进度并试跑真实张量 | 双击 `start_viz.bat` 或运行 `python scripts/viz_pipeline.py` |

---

## 系统架构与双轨算力分工

### 1. 本地 + 云端双轨工作流

```text
[本地 Windows + RTX 4080 Laptop]                  [Google Colab 免费 T4 GPU]
  ├─ VS Code 编写/调试代码 ─────── git push ──────> !git pull 拉取最新代码
  ├─ 录屏/标定/极速打标 -> dataset.zip ─上传Drive─> 拷贝至 /content/data/ 解压(避开I/O瓶颈)
  ├─ --dry-run / 实机低延迟推理 <── 下载best.pth ── python scripts/train.py (AMP + 断点续训)
  └─ 手机/浏览器实时查看 Loss 与混淆矩阵 <────────── W&B / SwanLab 在线看板
```

### 2. 三层解耦架构（V1 实现与 V2 演进）

| 层级 | 抽象基类（`src/interfaces.py`） | V1 当前实现 | V2 演进方向（暂不实现） |
| :--- | :--- | :--- | :--- |
| **采集层** | `CaptureProvider` | `WindowScreenCapture`（`mss` 局部窗口低延迟截屏） | 独立采集线程 + 环形帧缓冲 |
| **感知层** | `BasePerception` | `WindowClassifierPerception`（上下固定 ROI 窗 4 分类） | `TrackDetectorPerception`（全轨道目标检测） |
| **控制层** | `BaseController` | `V1RuleController`（防抖、齿轮切轨、长按状态维持） | TTI（撞击时间）运动学调度状态机 |

---

## 仓库目录导览

| 目录 / 文件 | 角色 | 说明 |
| :--- | :--- | :--- |
| `docs/` | **新手必读** | 6 份手把手中文实战手册（从环境安装、Git 协作到模型排错） |
| `configs/` | 基础设施 | `v0_capture.yaml`（ROI 与按键）与 `v1_train.yaml`（训练与增强超参） |
| `labs/` | **教学脚手架** | 第 1–2 周 3 个递进式 PyTorch Colab 实验 Notebook（带自测断言） |
| `notebooks/` | 基础设施 | `colab_train_runner.ipynb` 标准云端训练启动器 |
| `src/interfaces.py` | 基础设施 | V1/V2 通用数据契约与三层抽象基类 |
| `src/utils/`, `src/io/`, `src/controller/` | 基础设施 | 配置、日志、断点续训、Windows 截屏/按键、V1 规则控制器（全量可用） |
| `src/data/`, `src/models/`, `src/engine/trainer.py` | **教学脚手架** | 保留 `# TODO(Learner)` 的 PyTorch 核心模块（学习时亲手填完） |
| `solutions/` | 参考答案 | 与所有教学脚手架一一对应的完整可运行参考实现 |
| `scripts/` | 基础设施 | 标定、I/O 测速、抽帧、极速打标、打包、统一训练入口、实机推理（含 `--dry-run`） |
| `tests/test_smoke.py` | 验证套件 | 冒烟测试：验证配置、参考实现前向/训练步进、数据打包与虚拟推理链路 |

---

## V1 类别固定映射

| 类别 ID | 名称 | 含义 | 默认打标快捷键 |
| :---: | :--- | :--- | :---: |
| `0` | `empty` | 空判定窗 / 纯背景 | `0` |
| `1` | `hit` | 普通击打音符（含连打头、红心/音符等可击打目标） | `1` |
| `2` | `gear` | 齿轮障碍（地面齿轮需切上轨躲避，空中齿轮需切下轨躲避） | `2` |
| `3` | `hold` | 长按音符（长按头与持续段） | `3` |

---

## 常用命令速查

```bash
# 1. 运行冒烟测试（验证仓库基础设施与参考实现可运行）
pytest tests/test_smoke.py -v

# 2. V0：交互式标定 1280x720 游戏窗口内的上下判定窗 ROI
python scripts/01_calibrate_roi.py --config configs/v0_capture.yaml

# 3. V0：测试本机截屏 FPS、延迟与模拟按键链路
python scripts/02_test_io_latency.py --config configs/v0_capture.yaml

# 4. V0：从游戏录屏中按帧间隔裁出上下判定窗切片
python scripts/03_slice_video.py --video data/raw_videos/demo.mp4 --config configs/v0_capture.yaml

# 5. V0：极速单手快捷键人工分拣打标（支持断点续标与撤销）
python scripts/04_quick_labeler.py --input-dir data/unlabeled --output-dir data/labeled

# 6. V0：检查类别分布、划分 train/val 并打成单一 dataset.zip 上传 Google Drive
python scripts/05_pack_dataset.py --input-dir data/labeled --output-dir data/dataset --zip-path data/dataset.zip

# 7. V1：训练模型（加 --use-solution 可先用参考版跑通验证；Colab 同样调用此命令）
python scripts/train.py --config configs/v1_train.yaml --use-solution

# 8. V1：本地 4080 实机推理（强烈建议先加 --dry-run 仅看预测不按键！）
python scripts/run_ai.py --capture-config configs/v0_capture.yaml --train-config configs/v1_train.yaml --checkpoint checkpoints/v1_baseline/best.pth --dry-run --use-solution
```

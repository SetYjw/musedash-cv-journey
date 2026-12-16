# Colab 远程 GPU 训练标准操作手册（SOP）

这份手册带你演练工业界最标准的**“本地写代码 + Git 同步 + 云端 GPU 异步训练 + 在线看板监控”**流程。

> Git 还不熟？先看 [06_GIT_AND_WORKTREE_GUIDE.md](06_GIT_AND_WORKTREE_GUIDE.md)：提交、分支、工作树，以及怎样让 Colab 训练指定的实验分支。

> **重要纪律**：本项目**禁止**配置 Colab SSH 内网穿透（极易触发 Google 风控封号/强制断连）。规范的“VS Code 改代码 → `git push` → Colab `!git pull`”既安全又自带完整版本历史，每一组实验参数都有迹可循。

---

## 一、标准 7 步迭代闭环（每次炼丹照着做）

```text
[1] 本地 VS Code 改代码/调参 (configs/v1_train.yaml)
        │
        ▼
[2] 本地 1–2 Epoch 小冒烟验证（10 秒内暴露语法/维度 Bug，别把低级报错带去云端！）
        │
        ▼
[3] git add / commit / push 到 GitHub
        │
        ▼
[4] 打开 Google Colab -> 切换 T4 GPU -> 运行 notebooks/colab_train_runner.ipynb
        │  (挂载 Drive -> 读 Secrets -> git pull -> 拷 dataset.zip 到 /content/ 解压 -> 启动 train.py)
        ▼
[5] 手机或电脑打开 W&B / SwanLab 网页实时看 Loss、Val Macro-F1 与混淆矩阵
        │
        ▼  (如果中途断连？重连 GPU 后直接重跑同一个 Notebook，--resume 会自动接续！)
[6] 训练结束自动同步 best.pth + confusion_matrix_best.png + misclassified_best/ 回 Google Drive
        │
        ▼
[7] 从 Google Drive 下载 best.pth 到本地 checkpoints/v1_baseline/，用 --dry-run 实机验证
```

---

## 二、逐步实操说明

### Step 1：本地小样本冒烟（强烈推荐的工程习惯）

在把代码推送到 Colab 前，先在本地花 10 秒确认代码绝对不会在第 1 步崩溃：

```powershell
# 跑 1 个 Epoch 快速验通数据加载、前向、反传、验证与权重保存
python scripts/train.py --config configs/v1_train.yaml --epochs 1 --output-dir checkpoints/local_smoke
```

### Step 2：提交并推送到 GitHub

```powershell
git status
git add configs/v1_train.yaml src/
git commit -m "exp: tune color jitter and class_weight_power=0.5"
git push
```

### Step 3：打开 Colab 启动器并确认 GPU 运行时

1. 在浏览器打开 [Google Colab](https://colab.research.google.com/)。
2. 通过 `文件 -> 打开笔记本 -> GitHub` 打开你仓库里的 `notebooks/colab_train_runner.ipynb`（或直接上传一次保存到 Drive）。
3. **关键一步**：点击顶部菜单 `代码执行程序（Runtime） -> 更改运行时类型（Change runtime type）`，将硬件加速器选为 **T4 GPU**，保存。

### Step 4：按顺序运行启动器的 7 个单元格

`notebooks/colab_train_runner.ipynb` 已经为你写好了全部工程避坑逻辑：

| 单元格 | 作用 | 核心工程原理 |
| :---: | :--- | :--- |
| **Cell 1** | `!nvidia-smi` 检查显卡 | 防止忘记切 GPU 白跑 CPU |
| **Cell 2** | 挂载 Google Drive | 连接云端持久化网盘，防止 Colab 实例回收后权重归零 |
| **Cell 3** | 从 Colab Secrets 读取 API Key | 安全注入 `WANDB_API_KEY` / `SWANLAB_API_KEY`，严禁明文写进代码 |
| **Cell 4** | `git clone` 或 `git pull` + 安装依赖 | 保持云端代码与本地 GitHub 最新提交 100% 同步 |
| **Cell 5** | 复制 `dataset.zip` 到 `/content/data/` 并解压 | **性能关键！** 直接读 Drive 里的几千张小图会卡成幻灯片，拷到本地 SSD `/content/` 训练提速 5–15 倍 |
| **Cell 6** | 启动 `train.py --resume` | 自动从 Drive 同步旧断点（如有），开启 AMP 混合精度训练 |
| **Cell 7** | 回传最佳权重、混淆矩阵与错例图到 Drive | 即使实例关闭，所有产出已安全保存在 `MyDrive/musedash-cv-journey/checkpoints/` |

### Step 5：如果训练到一半 Colab 免费版断连了怎么办？

完全不用慌！因为我们的 `scripts/train.py` 每完成 1 个 Epoch 都会原子写入 `last.pth`（包含模型参数、优化器动量、学习率调度器、AMP Scaler 状态和历史最佳指标），且 Colab Notebook 会自动将其同步到 Google Drive：

1. 重新连接一个新的 T4 GPU 运行时；
2. 从 Cell 1 到 Cell 6 重新顺序运行一遍（保持 `RUN_NAME` 一致）；
3. Cell 6 会自动先把 Drive 里保存的 `last.pth` 拷回本地输出目录，再带上 `--resume` 参数从上次中断的下一个 Epoch 无缝接着训练！

### Step 6：下载模型回本地 RTX 4080

在 Google Drive 打开 `MyDrive/musedash-cv-journey/checkpoints/<你的实验名>/`，下载：
- `best.pth` → 放到本地 `e:\musedash-cv-journey\checkpoints\v1_baseline\best.pth`
- `confusion_matrix_best.png` 与 `misclassified_best/` → 放到本地复盘分析（详见 [docs/04_DEBUG_AND_ITERATION.md](04_DEBUG_AND_ITERATION.md)）。

---

## 三、Colab 新手高频踩坑对照表

| 踩坑现象 | 真正原因 | 正确做法 |
| :--- | :--- | :--- |
| 第 1 个 Epoch 跑了 5 分钟还没动 | ① 没切 GPU，在用 CPU 跑；② 直接让 `train_dir` 指向了 `/content/drive/MyDrive/...` 里的碎图片文件夹 | ① 核对 Cell 1 输出有 `Tesla T4`；② 始终用 Cell 5 把 `dataset.zip` 拷到 `/content/data/` 解压后再训 |
| 电脑休眠或断开后，训练好的 `best.pth` 找不到了 | 只存到了 `/content/` 临时盘，Colab 实例回收后会彻底清空 | 务必运行 Cell 7 同步回 Drive，或将 `--output-dir` 直接设到 Drive 的实验目录（仅存几个 `.pth` 没 I/O 瓶颈） |
| 报错 `NotImplementedError: TODO(Learner)` | 你在 `src/` 里的脚手架还没填完就推上去了 | 填完 `src/` 并通过本地自测再 push；若只是想先测试 Colab 流程，在 Cell 6 把 `USE_SOLUTION = True` 即可 |
| W&B / SwanLab 报错提示未登录 | Secrets 里的名字拼错，或忘了打开 `Notebook access` 开关 | 检查左侧 🔑 Secrets 中名称是否为 `WANDB_API_KEY` 或 `SWANLAB_API_KEY` 且开关已开启；离线也可设 `LOG_BACKEND = "none"` |
| `git pull` 提示本地文件冲突 | 在 Colab 里手动改了仓库内的 `.py` 或 `.yaml` 文件 | 严禁在 Colab 直接手改源码！在 Colab 执行 `!git reset --hard origin/main && git pull` 恢复干净，所有修改一律回本地 VS Code 做 |
| 报错 `CUDA out of memory` | `batch_size` 设太大（比如把 `SimpleCNN` 换成了 `resnet18` 且开了大分辨率） | 将 `configs/v1_train.yaml` 中的 `batch_size` 从 `64` 降到 `32` |

# 第 0 天：零基础启动总览（START HERE）

欢迎来到 **Muse Dash CV Journey (V1)**！  
你已经有 Python 和 C++ 基础，但这是你第一次从零动手学习 PyTorch 计算机视觉与云端训练流水线。面对几十个文件完全不用慌——**这份文档就是为你“减负”的**。

---

## 一、先定心：第一天你只需要关心什么？

为了避免认知过载，请严格按下面这张“关注边界表”行动：

| 分类 | 文件 / 目录 | 第 0–1 天要不要看？ |
| :--- | :--- | :---: |
| **今天必看** | `docs/00_START_HERE.md`（本文件） | **必须看** |
| **第 1 周主战场** | `docs/01_LEARNING_ROADMAP.md` 与 `labs/01_tensor_and_autograd.ipynb` | **从这里起步** |
| **先别管，第 2–3 周再看** | `src/data/`, `src/models/`, `src/engine/trainer.py`, `scripts/01~05` | 暂不关心 |
| **参考答案（卡壳再翻）** | `solutions/` | 先自己写，卡壳 15 分钟后再对照 |
| **全自动底座（开箱即用）** | `src/io/`, `src/utils/`, `src/controller/`, `src/interfaces.py` | 不必手改，知道存在即可 |

> **一句话总结**：第 0 天只需完成「本地环境装好 → 冒烟测试跑通 → GitHub / Drive / 看板账号就绪」三件事；第 1 天直接打开 `labs/01_tensor_and_autograd.ipynb` 开始写第一行 PyTorch！

---

## 二、第一步：配置本地 Windows + RTX 4080 Python 环境

你的笔记本配备 **RTX 4080 Laptop GPU**，非常适合本地快速小实验与低延迟实机推理。

### 1. 创建独立虚拟环境（推荐使用 Python 3.12）

> **注意**：如果你的电脑同时装了 MSYS2 Python（如 3.14）和官方 Python 3.12，请**务必使用 `py -3.12`** 创建虚拟环境，因为 PyTorch 官方预编译 CUDA 轮子对 Python 3.10–3.12 支持最稳定。

在仓库根目录 `e:\musedash-cv-journey` 打开 PowerShell 终端，执行：

```powershell
# 1. 用 Python 3.12 创建项目专属虚拟环境 .venv
py -3.12 -m venv .venv

# 2. 激活虚拟环境（如果提示执行策略限制，可先运行：Set-ExecutionPolicy -Scope CurrentUser RemoteSigned）
.\.venv\Scripts\Activate.ps1

# 3. 升级 pip
python -m pip install --upgrade pip
```

激活成功后，终端提示符最前面会出现 `(.venv)`。

### 2. 安装 CUDA 版 PyTorch（最容易踩坑的一步！）

**千万不要直接运行 `pip install torch`**！在 Windows 上直接 `pip install torch` 默认会安装 **CPU 版本**，白白浪费你的 4080 显卡。

请使用 PyTorch 官方 CUDA 索引源安装（以 CUDA 12.4 为例，兼容 40 系显卡主流驱动）：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 3. 安装本项目其余本地依赖

```powershell
pip install -r requirements-local.txt
```

### 4. 一行命令验证 RTX 4080 是否已被 PyTorch 识别

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA可用:', torch.cuda.is_available()); print('显卡型号:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无')"
```

**合格输出示例**：
```text
PyTorch: 2.5.1+cu124
CUDA可用: True
显卡型号: NVIDIA GeForce RTX 4080 Laptop GPU
```

如果 `CUDA可用: False`：
1. 检查是否激活了 `.venv`（运行 `where.exe python` 确认指向 `.venv\Scripts\python.exe`）。
2. 检查版本号末尾是否带 `+cu124` 或 `+cu121`；如果不带，说明装成了 CPU 版，先 `pip uninstall torch torchvision` 再用上面的 `--index-url` 重装。
3. 在终端运行 `nvidia-smi`，确认本机 NVIDIA 驱动已正常安装（驱动 CUDA 版本需 >= 12.1）。

### 5. 跑通仓库冒烟测试（确认一切就绪）

```powershell
pytest tests/test_smoke.py -v
```

看到所有测试均为 `PASSED` 即表示你的本地基础设施完全打通！

---

## 三、第二步：打通云端三件套（GitHub + Google Drive + W&B / SwanLab）

本项目的核心工程训练目标之一，是让你熟练掌握工业界标准的**“本地写代码 → Git 同步 → 云端 GPU 训练 → 在线看板监控”**工作流。第 0 天先把账号和目录准备好（大约 10 分钟）：

### 1. 创建 GitHub 仓库并推送代码

1. 登录 [GitHub](https://github.com/)，点击右上角 `+ -> New repository`，命名为 `musedash-cv-journey`（建议设为 Private 或 Public 均可；若设为 Public，Colab `!git clone` 最省心无需配置 Token）。
2. 在本地项目根目录执行：

```powershell
git init
git add .
git commit -m "chore: initialize musedash-cv-journey V1 infrastructure"
git branch -M main
git remote add origin https://github.com/<你的用户名>/musedash-cv-journey.git
git push -u origin main
```

> **安全检查**：`.gitignore` 已经自动忽略了 `data/`、`checkpoints/`、`*.mp4`、`*.zip` 和 `.env`，所以大文件和密钥绝不会被误提交到 GitHub。

### 2. 在 Google Drive 建好云端数据与权重目录

打开你的 [Google Drive](https://drive.google.com/)，在“我的云端硬盘（MyDrive）”下新建如下文件夹结构：

```text
MyDrive/
└── musedash-cv-journey/
    ├── datasets/        # 将来放本地打好的单一 dataset.zip
    └── checkpoints/     # Colab 训练完自动同步回来的 best.pth 与混淆矩阵图
```

### 3. 注册实验看板（W&B 或 SwanLab 二选一）并存入 Colab Secrets

训练神经网络时，盯着终端刷屏看数字效率很低；用实验看板可以在手机和电脑浏览器上实时看 Loss 曲线、宏平均 F1 和混淆矩阵图。

- **选项 A：Weights & Biases（W&B，国际通用）**
  1. 注册 [wandb.ai](https://wandb.ai/) 免费个人账号。
  2. 打开 [wandb.ai/authorize](https://wandb.ai/authorize) 复制你的 API Key。
- **选项 B：SwanLab（国内直连流畅，中文界面）**
  1. 注册 [swanlab.cn](https://swanlab.cn/) 免费账号。
  2. 在个人设置中复制你的 API Key。

**把 Key 存进 Google Colab Secrets（严禁写死在代码或 Notebook 里！）**：
1. 打开 [Google Colab](https://colab.research.google.com/)，随便打开一个 Notebook（比如上传或从 GitHub 打开本仓库的 `notebooks/colab_train_runner.ipynb`）。
2. 点击左侧边栏的 **🔑 钥匙图标（Secrets）**。
3. 点击「添加新密钥（Add new secret）」：
   - 若用 W&B：名称填 `WANDB_API_KEY`，值粘贴你的 Key，并打开 **Notebook access** 开关。
   - 若用 SwanLab：名称填 `SWANLAB_API_KEY`，值粘贴你的 Key，并打开 **Notebook access** 开关。

---

## 四、常见第 0 天报错速查

| 现象 / 报错 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| PowerShell 报错“在此系统上禁止运行脚本” | Windows 默认禁止 `.ps1` 激活脚本 | 运行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 后重新激活 |
| `python` 版本是 3.14 且找不到 torch | MSYS2 Python 排在 PATH 前面 | 务必用 `py -3.12 -m venv .venv` 建环境并激活 `.venv` |
| `torch.cuda.is_available()` 为 `False` | 安装了 CPU 版 torch | `pip uninstall -y torch torchvision` 后加 `--index-url https://download.pytorch.org/whl/cu124` 重装 |
| `ModuleNotFoundError: No module named 'src'` | 在 `scripts/` 目录内运行了命令 | 请始终在仓库**根目录** `e:\musedash-cv-journey` 运行所有 `python scripts/...` 与 `pytest` 命令 |

---

## 五、接下来做什么？

完成上面的验证后，你就可以正式进入第 1 周学习了！请打开：
👉 [docs/01_LEARNING_ROADMAP.md](01_LEARNING_ROADMAP.md)

# Git、版本管理与工作树：从本地到 Colab 的实战教程

这份教程配合 [02_COLAB_REMOTE_WORKFLOW.md](02_COLAB_REMOTE_WORKFLOW.md) 使用。02 讲的是 Colab 那一端怎么点按钮；这里讲的是**代码怎么从你的电脑安全、可追溯地走到 Colab**，以及出了错怎么退回去。

读完你应该能做到：

1. 看懂 `git status` 和 `git log`，知道自己的改动现在在哪一层。
2. 每个实验开一个分支，用工作树同时开着两份代码而不互相干扰。
3. 把实验分支推到 GitHub，让 Colab 训练**这一个分支**，训练结果和提交一一对应。
4. 改错了、提交错了、推错了，都知道用哪条命令退回去。

> 所有命令都在 PowerShell 或 VS Code 终端里运行；`<尖括号>` 里的内容换成你自己的。

---

## 1. 全景：代码在哪四个地方

```text
 你的电脑                                         GitHub                 Colab
┌──────────────────────────────────────┐      ┌──────────────┐      ┌──────────────────────┐
│ 工作区   你正在编辑的文件              │      │ origin/main   │      │ /content/musedash-…   │
│   │ git add                          │      │ origin/exp/…  │      │ 只拉取，不修改         │
│ 暂存区   下一次提交要包含的改动          │      │              │      │                      │
│   │ git commit                       │ push │              │ pull │ train.py 产出的权重    │
│ 本地仓库  提交历史（main、exp/… 分支）  ├─────►│              ├─────►│ → Google Drive        │
└──────────────────────────────────────┘      └──────────────┘      └──────────────────────┘
```

- **改动没有 `add`**：只在工作区，Git 还没记住。
- **`add` 了没 `commit`**：在暂存区，随时可以撤回。
- **`commit` 了没 `push`**：只在你电脑上，Colab 看不到。
- **`push` 了**：GitHub 上有了，Colab 才能 `git pull` 到。

最常见的困惑是「我明明改了，Colab 怎么还是旧代码」。答案几乎总是：还停在前三层中的某一层。

**用本仓库的真实情况检查一下**（写这份教程时，本地 `main` 有 4 个提交还没推送）：

```powershell
git fetch origin
git status
```

输出里的 `Your branch is ahead of 'origin/main' by 4 commits` 就是在说：GitHub 上还没有这 4 个提交，Colab 拉到的是旧版本。

---

## 2. 每天都用的 10 条命令

| 命令 | 做什么 | 什么时候用 |
| :-- | :-- | :-- |
| `git status` | 看当前在哪个分支、哪些文件改了、领先或落后远程几个提交 | **任何操作前先看一眼** |
| `git diff` | 看工作区还没 `add` 的具体改动 | 提交前自查 |
| `git diff --staged` | 看已经 `add`、即将提交的改动 | 提交前最后一眼 |
| `git add <文件>` | 把改动放进暂存区 | 挑出这次要提交的文件 |
| `git add -p` | 逐块询问要不要暂存 | 一个文件里混了两件事时 |
| `git commit -m "<说明>"` | 把暂存区存成一个提交 | 完成一件完整的小事 |
| `git log --oneline --graph -10` | 看最近 10 个提交和分支走向 | 确认提交在哪条分支上 |
| `git switch <分支>` | 切换分支 | 换到另一项工作 |
| `git push` | 把本地提交推到 GitHub | 想让 Colab 用到之前 |
| `git pull` | 拉取并合并远程的新提交 | 在另一台机器或 Colab 上同步 |

**不要用 `git add .` 或 `git add -A` 一把梭。** 本仓库的 `.gitignore` 已经挡住了数据、权重和密钥，但新出现的临时文件、notebook 输出不一定被挡住。按文件名添加，提交前用 `git diff --staged` 看一遍。

### 提交说明怎么写

一行，动词开头，说清这次改了什么。本仓库用的前缀：

| 前缀 | 用途 | 例子 |
| :-- | :-- | :-- |
| `feat:` | 新功能 | `feat: add class-weighted loss to trainer` |
| `fix:` | 修错 | `fix: keep batch dim in flatten` |
| `exp:` | 实验参数调整 | `exp: lr 3e-4, color jitter 0.3` |
| `docs:` | 文档 | `docs: add git and worktree guide` |
| `chore:` | 杂项维护 | `chore: bump requirements` |

`exp:` 提交尤其重要：之后看 W&B 曲线时，凭提交号就能找回当时到底改了哪几个超参。

---

## 3. 分支：每个实验一条线

`main` 只放**确认能跑、效果不倒退**的代码。新功能、新实验一律先开分支：

```powershell
git switch main
git pull                      # 先和 GitHub 对齐
git switch -c exp/lr-3e-4     # 新建并切到实验分支
# ……改 configs/v1_train.yaml、本地冒烟……
git add configs/v1_train.yaml
git commit -m "exp: lr 3e-4"
```

命名约定：`exp/<改了什么>` 放实验，`feat/<功能>` 放新功能，`fix/<问题>` 放修错。

实验结束后两种结局：

```powershell
# 结局 A：效果更好，并入 main
git switch main
git merge --ff-only exp/lr-3e-4   # 只允许快进；失败说明 main 期间有新提交，先看清再合
git push
git branch -d exp/lr-3e-4         # 已合并的分支可以安全删除

# 结局 B：效果不好，放弃
git switch main
git branch -D exp/lr-3e-4         # 大写 D：强制删除未合并分支，确认不要了再用
```

> `--ff-only` 的意思是：只有当 `main` 可以直接「往前走」到实验分支时才合并，不会悄悄生成合并提交。失败了反而是好事，它在提醒你两边都有新东西。

---

## 4. 工作树：同时打开两份代码

### 4.1 为什么需要

只用分支时，切换分支会改写同一个文件夹里的文件：

- Colab 正在训 `exp/lr-3e-4`，你想在本地顺手修个 bug，切到 `main` 就要先处理没提交的改动；
- 教学台在 `viz-v4` 分支上改，`labs/` 里你的作业在 `main` 上写，来回切换容易把两边的改动混在一起。

**工作树**让同一个仓库同时有多个文件夹，每个文件夹检出一个分支，互不干扰，提交历史仍然是同一份。

### 4.2 本仓库用过的布局

```text
E:/musedash-cv-journey/                         ← 主工作树，分支 main（你的作业在这里）
E:/AI-Worktrees/musedash-cv-journey/viz-v4/     ← 工作树，分支 viz-v4（教学台 V4）
E:/AI-Worktrees/musedash-cv-journey/git-colab-guide/ ← 工作树，分支 docs-git-colab（本教程）
```

这两棵工作树在分支并入 `main` 后已经移除，分支也删掉了。这就是一个任务的完整生命周期：开工作树 → 提交 → 合并 → 移除工作树 → 删分支。

查看现有工作树：

```powershell
git worktree list
```

### 4.3 新建、使用、移除

```powershell
# 新建：从 main 开一个新分支 exp/strong-aug，放到独立文件夹
git worktree add -b exp/strong-aug E:/AI-Worktrees/musedash-cv-journey/strong-aug main

# 使用：用 VS Code 打开那个文件夹，正常编辑、提交、推送
code E:/AI-Worktrees/musedash-cv-journey/strong-aug

# 移除前检查：没有未提交的改动、提交已经推送或合并
git -C E:/AI-Worktrees/musedash-cv-journey/strong-aug status
git worktree remove E:/AI-Worktrees/musedash-cv-journey/strong-aug
```

`git worktree remove` 在有未提交改动时会拒绝执行，这是保护。**不要加 `--force` 绕过它**，先看清楚是什么改动。

### 4.4 本仓库的三个注意点

| 现象 | 原因 | 做法 |
| :-- | :-- | :-- |
| 工作树里 `start_viz.bat`、`.venv` 用不了 | `.venv/` 被 `.gitignore` 忽略，新工作树里没有 | 直接用主仓库的解释器：`E:\musedash-cv-journey\.venv\Scripts\python.exe <脚本>` |
| 工作树里没有 `labs/_lab_data` | 数据也被忽略 | 建一个目录联接指向主仓库数据（只是快捷方式，不复制）：`New-Item -ItemType Junction -Path <工作树>\labs\_lab_data -Target E:\musedash-cv-journey\labs\_lab_data` |
| 提示分支已在别处检出 | 同一个分支不能同时出现在两棵工作树里 | 换一个分支名，或先到原来那棵树里切走 |

> **删工作树前先删联接**：联接里看到的是主仓库的真实数据。先用 `cmd /c rmdir <工作树>\labs\_lab_data` 只删联接本身，再 `git worktree remove`。

---

## 5. 和 Colab 协作的完整流程

### 5.1 第一次配置（只做一次）

1. **把 `main` 推上去**：`git switch main`，`git push`。Colab 只认 GitHub 上的提交。
2. **设置启动器里的仓库地址**：打开 `notebooks/colab_train_runner.ipynb` 的配置单元，把 `REPO_URL` 改成你的仓库地址。
3. **私有仓库才需要这一步**：在 GitHub「Settings → Developer settings → Fine-grained tokens」建一个只对本仓库有只读权限的令牌，存进 Colab 左侧的 🔑 Secrets，名字叫 `GITHUB_TOKEN`，打开 `Notebook access`。克隆时这样用，令牌不会出现在笔记本里：

   ```python
   from google.colab import userdata
   token = userdata.get("GITHUB_TOKEN")
   !git clone -b {BRANCH} https://x-access-token:{token}@github.com/<用户名>/musedash-cv-journey.git /content/musedash-cv-journey
   !git -C /content/musedash-cv-journey remote set-url origin https://github.com/<用户名>/musedash-cv-journey.git
   ```

   第二行把令牌从远程地址里删掉，避免它留在 `.git/config` 里。**不要把令牌写进任何会提交的文件。**

### 5.2 每次实验的 6 步

```text
本地                                                    Colab
[1] git worktree add -b exp/<名字> …  开实验工作树
[2] 改参数 → 1 轮本地冒烟                           
[3] git commit → git push -u origin exp/<名字>  ───►  [4] 启动器里 BRANCH = "exp/<名字>"
                                                         RUN_NAME = "<名字>-<提交号>"，从头运行
[6] 看结果：好就合并进 main，不好就删分支     ◄───  [5] 权重、混淆矩阵同步到 Drive（不进 Git）
```

**[3] 推送新分支**：第一次推送要加 `-u`，之后直接 `git push`。

```powershell
git push -u origin exp/strong-aug
git rev-parse --short HEAD        # 记下提交号，比如 a1b2c3d
```

**[4] 让训练结果能追溯到代码**：启动器配置单元里改两行。

```python
BRANCH = "exp/strong-aug"
RUN_NAME = "strong-aug-a1b2c3d"   # 名字 + 提交号：Drive 里的权重目录一眼对上代码版本
```

启动器的 Git 单元最后会打印 `git log -n 2 --oneline`，核对第一行的提交号和你记下的一致，再开始训练。

**[6] 结果怎么处理**：

- 权重、混淆矩阵、错例图留在 Google Drive，**不要提交进 Git**（`.gitignore` 已经忽略 `*.pth` 和 `checkpoints/`）。
- 只把**结论**带回仓库：在实验分支上追加一个提交，例如在提交说明里写 `exp: strong-aug val macro-F1 0.81 -> 0.84`，然后按第 3 节合并或放弃。

### 5.3 Colab 端的纪律

| 规则 | 原因 |
| :-- | :-- |
| Colab 里**只拉取，不改源码** | 在 Colab 改的文件下次 `git pull` 会冲突，而且改动不会回到你的电脑 |
| 需要改参数就回本地改、提交、推送，再在 Colab 重跑 Git 单元 | 每次训练都对应一个确定的提交 |
| Colab 里 `git pull` 冲突时：`!git -C /content/musedash-cv-journey reset --hard origin/<分支>` | 这里的克隆是一次性的，丢掉本地改动没有损失。**这条命令只在 Colab 里用**，在你自己电脑上会抹掉未提交的作业 |

---

## 6. 后悔药：改错了怎么退

先 `git status` 看清处境，再对号入座：

| 处境 | 命令 | 会丢东西吗 |
| :-- | :-- | :-- |
| 改了文件，还没 `add`，想恢复原样 | `git restore <文件>` | **会**，这个文件未提交的改动直接丢失 |
| `add` 错了，想撤出暂存区 | `git restore --staged <文件>` | 不会，改动还在工作区 |
| 刚提交，说明写错或漏了文件，**还没推送** | 改好后 `git add <文件>`，再 `git commit --amend` | 不会 |
| 最近一个提交不要了，**还没推送**，改动想留着 | `git reset --soft HEAD~1` | 不会，改动回到暂存区 |
| 已经推送的提交有问题 | `git revert <提交号>` | 不会，生成一个反向提交，历史保留 |
| 想临时放下手头改动去处理别的 | 用新工作树，或 `git stash` / `git stash pop` | 不会 |
| 觉得提交「丢了」 | `git reflog` 找到它的提交号，`git switch -c rescue <提交号>` | 不会，没有分支指向的提交默认至少保留 30 天 |

**三条红线**：

1. 已经推送的提交，不要 `commit --amend` 或 `reset` 后再 `push --force`，GitHub 和 Colab 上的历史会对不上。
2. `git reset --hard`、`git restore <文件>`、`git branch -D` 都会丢东西，执行前先 `git status` 或 `git log` 确认。
3. 不要在主工作树里删除 `labs/_lab_data` 之类被忽略的目录，它们不在 Git 里，删了就没有了。

---

## 7. 什么进 Git，什么不进

| 进 Git | 不进 Git（`.gitignore` 已忽略） | 放哪里 |
| :-- | :-- | :-- |
| 源码、配置 `configs/*.yaml`、文档、notebook 本身 | 数据集 `/data/`、`labs/_lab_data/`、`*.zip` | Google Drive `MyDrive/musedash-cv-journey/datasets/` |
| `requirements-*.txt` | 权重 `*.pth`、`checkpoints/`、`runs/` | Drive 的实验目录 |
| 测试 `tests/` | 密钥 `.env`、`*.key` | Colab Secrets，本地环境变量 |
| | `.venv/`、`__pycache__/` | 每台机器各自生成 |

提交 notebook 前，在 VS Code 里先「清除所有输出」再保存，避免把大张图片和随机输出写进历史。

---

## 8. 动手练习（约 30 分钟）

在一个练习分支上完整走一遍，最后删掉，不影响 `main`。

1. **看状态**：在主仓库运行 `git status` 和 `git log --oneline --graph -5`，说出当前分支、领先远程几个提交。
2. **开工作树**：`git worktree add -b exp/practice E:/AI-Worktrees/musedash-cv-journey/practice main`，再 `git worktree list` 确认多了一行。
3. **改一处并提交**：在新工作树里把 `configs/v1_train.yaml` 里 `train:` 下的 `epochs: 30` 改成 `2`，`git diff` 看改动，`git add`、`git commit -m "exp: practice 2 epochs"`。
4. **看两边互不影响**：回主仓库打开同一个文件，`epochs` 仍是原值。
5. **练后悔药**：在练习工作树里 `git reset --soft HEAD~1`，`git status` 看到改动回到暂存区；再重新提交一次。
6. **推送并在 Colab 检出**（可选，需要已完成第 5.1 节）：`git push -u origin exp/practice`，在启动器里设 `BRANCH = "exp/practice"`，只运行到 Git 单元，确认打印的提交号一致。
7. **收尾**：

   ```powershell
   git worktree remove E:/AI-Worktrees/musedash-cv-journey/practice
   git branch -D exp/practice
   git push origin --delete exp/practice   # 只有第 6 步推送过才需要
   ```

做完后 `git worktree list` 和 `git branch -a` 应该回到练习前的样子。

---

## 9. 速查表

```powershell
# 看
git status
git log --oneline --graph -10
git diff / git diff --staged
git worktree list

# 存
git add <文件>
git commit -m "<前缀>: <说明>"
git push                       # 新分支第一次：git push -u origin <分支>

# 分支
git switch -c exp/<名字>        # 新建并切换
git switch main
git merge --ff-only exp/<名字>
git branch -d exp/<名字>        # 删已合并分支

# 工作树
git worktree add -b <分支> E:/AI-Worktrees/musedash-cv-journey/<任务> main
git worktree remove E:/AI-Worktrees/musedash-cv-journey/<任务>

# 后悔药
git restore --staged <文件>     # 撤出暂存区
git commit --amend              # 修改最近一次未推送的提交
git revert <提交号>             # 撤销已推送的提交
git reflog                      # 找回「丢失」的提交
```

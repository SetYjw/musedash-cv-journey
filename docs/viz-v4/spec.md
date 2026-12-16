# 教学工作台 V4 · 审计整合与前后端唯一技术契约（spec.md）

> 审计与整合：独立审计整合方｜总负责人：Claude｜后端与主体实现：GPT｜视觉规范：Claude 与 Gemini 另出。
> 最高依据：[brief.md](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/docs/viz-v4/brief.md)（硬约束：**视觉上不拥挤，一眼分清主次层次**）。
> 审计对象：[proposal-claude.md](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/docs/viz-v4/proposal-claude.md)、[proposal-gpt.md](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/docs/viz-v4/proposal-gpt.md)。
> 范围限定：`src/viz/`、`scripts/viz_pipeline.py`、`tests/test_viz.py`、`docs/viz-v4/`。**严禁修改** `labs/`、`solutions/` 及学习者 `src/`（只读引用）。

---

## §00 审计结论与裁决

### 0.1 事实核实结果（对照当前工作树实测与源码）

所有数据、数值与代码结构均在 `E:/AI-Worktrees/musedash-cv-journey/viz-v4` 使用 `.venv/Scripts/python.exe` 实测核对：

| 核实项 | 代码 / 实测事实 | Claude 方案核实 | GPT 方案核实 |
| :--- | :--- | :--- | :--- |
| **Autograd 探针数值** | [prober.py:190-232](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/src/viz/prober.py#L190-L232) 用无噪声 `x = linspace(-2, 2, 128)`, `y = 3.5*x - 1.2`, `w=0, b=0, lr=0.05`（注：`labs/01` Cell 7 含 `0.1*randn` 噪声）：`pred` 全 `0`；`loss0 = 18.030552`；`w.grad = -9.480315`；`b.grad = 2.400000`；`w1 = 0.474016`；`b1 = -0.120000`；`loss1 = 13.567438`；第 200 步 `w = 3.500, b = -1.200, loss200 ≈ 0`。二次反传 `3 → 6` 来自**独立标量** `demo = tensor([1.0], requires_grad=True)` 对 `3 * demo` 反传两次，**不是 `w.grad`**。 | 数值 `18.03 / -9.48 / 0.474 / lr=0.05` 属实；**但存在事实错误**：第 149 行将 `3 → 6` 错写成「`w.grad` 两次 3 → 6」，混淆了两个实验。 | 全部数值（含 `x=2 → y=5.8`、`b1=-0.12`）与独立标量 `d=1` 的 `3 → 6` 实验均完全属实。 |
| **Lab 02 样本与代码** | `train_ds = 6000`、`batch_size = 64` → `93×64 + 48 = 94` 批，末批 `48` 张；`val_ds = 1000` → 16 批（末批 40）；5 轮；`Normalize((0.5,), (0.5,))`；`AdamW(lr=1e-3)`（默认 `wd=0.01`）。学习者 [02_mlp_mnist_pipeline.ipynb](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/labs/02_mlp_mnist_pipeline.ipynb) 把 `images, labels` 改名为 `x, y`，且有 3 处 `return` 后不可达 `raise`；当前扫描 `Lab 02 = 6/6`。 | 6000、64、`6/6` 属实。 | 6000/64 末批 48、学习者 `x, y` 改名、6/6 进度均属实。 |
| **Lab 03 形状链与进度** | `8000` 训练 / `1000` 验证、64 批（125 整批）、6 轮；`ColorJitter(0.2, 0.2)` + 三通道 CIFAR-10 `Normalize`；`[B,3,32,32] → stage1 [B,32,16,16] → stage2 [B,64,8,8] → stage3 [B,128,4,4] → pool [B,128,1,1] → head [B,10]`；`AdamW(lr=1e-3, wd=1e-4)`；Cell 7 训练与验证为**内联循环**且验证不计算 `val_loss`。`labs/03` Cell 2 的 `train_tf/eval_tf` **由仓库提供（`ready`，无 TODO）**，首个 TODO 在 Cell 4 `MiniCIFARCNN`。 | **多处不精确**：称 Lab 03 仅改 transforms/模型/数据集「其余不变」，且第 231 行误把 `Normalize 0.5` 列为共享超参（实际改了三通道 Normalize、`wd=1e-4`、6 轮、8000 样本、内联循环）。 | 形状链、8000/1000、6 轮、内联循环均属实；**但文案有小误**：第 7 行写「接着写 Lab 03 的图像变换，点一次直达 `train_tf`」，实际 `train_tf` 已由仓库写好，并无 TODO。 |
| **V1 代码规模** | [scripts/train.py](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/scripts/train.py)（419 行）+ `solutions/` 4 个模块（合计 379 行）共 ~800 行；默认配置 `configs/v1_train.yaml` 为 `simple_cnn`, `image_size=64`, `batch_size=64`, `epochs=30`, `power=0.5`, `grad_clip_norm=1.0`。 | **不可行假设**：要求 V1 单脚本 ≤ 90 行且行宽 ≤ 72，无法完整容纳 Dataset + 权重 + 增强 + CNN + AMP/裁剪 + 指标 + 断点，且与学习者要填的 4 个 `src/` 文件脱节。 | 准确描述了 `mods` 跨文件结构、二元组/三元组差异、CPU 无 AMP 路径与断点逻辑；但直接暴露 419 行全文件易显杂乱，需限定默认视野与讲解范围。 |
| **实机控制器回放** | [prober.py:657-700](file:///E:/AI-Worktrees/musedash-cv-journey/viz-v4/src/viz/prober.py#L657-L700) 跑真实 `V1RuleController` 7 帧（0–96 ms）：0ms 上轨 tap、16ms 下轨 press、32ms hold 维持无动作、48ms 第 1 帧宽容无动作、64ms release、80ms 躲上轨 gear 对侧 tap、96ms 锁存无动作。 | 实机胶囊写得较简略（仅一句描述，未区分未训练模型与预设控制器序列）。 | 准确指出模型未训练与预设序列的区别，避免误导。 |
| **现有测试基线** | `pytest tests/test_viz.py` 当前 `23 passed, 38 subtests passed`（含 12 探针、扫描器、安全边界、追踪测试）。 | 提出文案字数预算与禁词 grep 测试（极佳）；但遗漏 `revision` 过期保护与 AST 字节/UTF-16 列转换。 | 安全、数值、AST 边界测试极全；但遗漏了防拥挤字数预算测试与 AI 元注释禁词检查。 |

### 0.2 重大发现（遗漏、过度设计、违反简报约束项）

1. **[Claude · 严重架构缺陷] 符号按裸名索引在真实脚本中必然冲突**：`lab02` 的 `train_one_epoch` 与 `evaluate` 同时定义了 `images`、`labels`、`logits`、`loss`、`bs`、`total_loss`、`correct`、`total`、`model`、`loader`、`criterion`、`device`，且前者 `loss` 带计算图参与反传，后者在 `inference_mode()` 下无梯度。按名字平铺索引会导致定义/使用链串线，直接教错数据流。
2. **[Claude · 契约与安全缺口] 缺少 `revision` 版本防脏读与错误契约**：未在 `/api/code`、`/api/trace`、`/api/probe` 保留 V3 的 `revision` 校验与 `409` 重同步，且未说明是否停止 `tracer.py` 自动执行学习者代码（与 Q1 自相矛盾）。
3. **[Claude · 960px 布局风险] 10 项单行步骤条 + 600px 代码宽偏挤**：步骤条放 8 段 + 左右 2 胶囊共 10 项，在 960px 下间距过紧；左栏按 72 字符不换行需 ~600px，挤压右栏至 ~340px 反而诱发拥挤。
4. **[GPT · 轻度过度耦合与入口隐蔽]**：静态 `GET /api/course` 强绑 `revision` 导致首屏请求串行化（应与 `/api/progress` 并行拉取）；把 Lab 01 与实机推理藏进阶段下拉菜单，降低了两个胶囊的可见性；右栏多层「原位替换 + 返回」在边看代码边查变量时不如固定骨架直观。
5. **[GPT · 缺失机检护栏]**：未将简报的「删掉 AI 元注释」和「不拥挤字数上限」写成自动化单测。

### 0.3 分歧逐项裁决表

| # | 分歧议题 | Claude 方案 | GPT 方案 | 最终裁决与理由 |
| :-: | :--- | :--- | :--- | :--- |
| **D1** | **步骤条粒度** | 8 段平铺 + 左右胶囊（共 10 项） | 5 主站 + 训练内 5 子站 | **采纳 GPT 的 5 主站（`准备数据 → 建模型 → 训练一批 ↻ → 验证 → 记录结果`）+ Claude 的细版地铁线视觉**。5 主站契合从零写脚本的 5 个心智块，960px 下极其舒展；`准备数据` 与 `训练一批` 内部再提供轻量二级子站（映射 V3 十槽追踪视图），点击代码行/符号自动联动，不把 10 个站全摊在顶栏。 |
| **D2** | **V1 代码形态** | 重写 ≤90 行单文件 `v1_musedash.py` | 直接读 `scripts/train.py` + `solutions/` 4 模块 | **采纳 GPT 的真实多文件直读，叠加「默认聚焦 `run_training` 核心路径」**。Lab 02/03 本身是分单元 Notebook，整理成两份可独立运行的单文件脚本（`src/viz/examples/lab02.py`、`lab03.py`，保留各自真实超参与 Lab 03 内联循环）；V1 则直读 `scripts/train.py` 与 `solutions/` 4 个模块，通过文件切换标签与 `mods[...]` 跨文件跳转阅读，零漂移且与学习者 `src/` 4 文件 1:1 对应。 |
| **D3** | **符号索引机制** | 按裸标识符名索引 | 按作用域 ID（如 `train.loss`）+ 共享 API 表 | **完全采纳 GPT 的作用域符号 ID + 共享 API 词条表**。彻底解决 `train_one_epoch`/`evaluate` 同名变量冲突，保证定义行、读写位置与数据流 100% 准确；相同库调用（如 `CrossEntropyLoss`、`AdamW`）共用 API 说明，避免文案冗余。 |
| **D4** | **追踪是否执行学习者代码** | 未明确移除旧执行逻辑（Q1 推迟新自检） | 彻底取消，追踪与探针仅跑参考实现 | **完全采纳 GPT：V4 永不自动执行学习者代码**。学习者文件仅做只读 AST 扫描与静态源码对照；追踪与探针一律运行参考实现（固定种子 CPU）。这从根源消除了混合回退复杂度与全部「参考实现运行中 / 学习者代码」元注释。 |
| **D5** | **Lab 01 / 实机胶囊入口** | 细步骤条左右两端 | 收进顶部阶段下拉菜单 | **采纳 Claude 的步骤条左右胶囊入口 + GPT/V3 的替换返回机制**。5 主站方案下 960px 横向空间充裕（每站 ~146px），左右胶囊 `Lab 01 原理` 与 `实机推理` 一眼可见且零增高；点开后用胶囊问题条替换 5 主站，左上角「← 返回当前阶段」无损恢复原文件、行、符号与样本。 |
| **D6** | **「我的代码」模式下是否隐藏数值图** | 未隐藏 | 隐藏数值图，仅保留静态说明与接口契约 | **完全采纳 GPT：隐藏实时数值图**。既然不执行学习者代码，把参考算出的 loss/梯度贴在个人代码旁既不诚实也易误导；保留静态符号说明、预期形状与避坑，并提供一键按钮「切回参考看实时数值」。 |
| **D7** | **首开落点** | 下一个未学段落（Lab 03） | 复习已完成基线 `Lab 02`，一键跳 `Lab 03` | **默认采纳 GPT（沿用 V3 §00 R-2 双信号）**：首开落 `focus`（当前 `lab02` `prep`，用真实 Fashion-MNIST 读通完整脚本），顶栏右侧常驻一键入口指向 `next_task`（当前 `lab03` `transform`，文案写「继续 Lab 03 · 图像变换 →」，纠正「接着写」误差）。同时列入文末待学习者拍板项。 |
| **D8** | **默写 / 自测形态** | 左栏三档 `完整\|骨架\|遮挡` 逐块点击揭开 | 右栏「自己写」三阶提示 + 自查清单 | **融合并精简**：左栏顶部仅保留「`阅读 \| 默写`」开关（默写态内切换「挖关键行 / 只留提纲」，点击遮挡条逐块揭开），右栏在默写态同步展示该步写作提示与可勾选自查清单（不计完成度、不执行输入）。一期不做自动判题。 |
| **D9** | **右栏内容结构** | 固定 5 块「变量卡」（后 2 块折叠） | 「问题引导」+ 单图/三行推导 + 原位替换 | **融合为「双态检查器」**：点步骤站显示**步骤视图**（问题标题 + 一句话结论 + 单张真实数据图 + 2–4 个关键符号入口）；点代码内任意符号切到**符号卡**（固定骨架：用途与维度着色形状 + `从哪来 / 这一步 / 到哪去` 可点击跳转 + 折叠的「怎么调用」与「常见写错」+ 一键「← 回到本步 / 查看数值图」）。兼顾初学者引导感与查变量效率，960×720 下不拥挤。 |

### 0.4 总负责人补充裁决（优先级高于本文其余各节）

- **L-1 学习者已拍板（2026-12-16）**：§8 四项全部按推荐执行——首开复习 Lab 02 + 顶栏「继续 Lab 03 · 图像变换 →」；V1 直读真实多文件；永不执行学习者代码，「我的代码」只做静态对照；默写一期 = 遮挡提纲 + 自查清单。
- **L-2 示例脚本可导入**：`src/viz/examples/lab02.py`、`lab03.py` 的函数与类定义在模块顶层，所有运行逻辑（读数据、训练、打印）放在 `main(argv)` 中并由 `if __name__ == "__main__":` 调用。`tracer.py` 用 `importlib` 按文件路径加载模块，只取定义，绝不触发 `main`。
- **L-3 V1 符号覆盖范围**：V1 只要求覆盖 `scripts/train.py::run_training` 函数体内的名字，以及 4 个 `solutions/` 模块中被 `run_training` 实际调用的顶层函数/类及其函数体内的局部名；其余（日志、远程同步、CLI 解析等）不出卡，代码照常显示但名字不可点。测试按此范围检查覆盖。
- **L-4 文案**：所有面向学习者的文字由 GPT 起草，必须是自然中文人话，遵守 §3 预算；合并前由 Claude 逐条审稿。不得出现英文术语堆砌、无主语的状态播报或开发者视角的来源说明。
- **L-5 兼容 V3 视图**：`/api/trace` 的 `steps.*` 字段格式保持与 V3 完全一致，保证 10 个视图渲染器可直接复用。
- **L-6 不提交**：实现者完成后不做 git 提交，由 Claude 审查通过后统一提交。

---

## §1 信息架构

### 1.1 核心主线：一份可运行的程序，两套视角

V4 的唯一主角是**完整、可本地跑通的参考程序**：
- **左栏（代码按写作顺序）**：从 `import` 到 `for epoch` 完整呈现，学习者永远不用滚整页去找代码；
- **顶部步骤条（按执行顺序导航）**：5 个主站构成细版地铁线，点哪一站，左栏自动滚动把对应锚点行置于视口上 1/3，右栏同步讲清这一步。

### 1.2 三阶段代码载体与迁移主线

| 阶段 `id` | 标题 | 代码载体（只读注册表） | 核心教学增量（相对上一阶段） | 本地数据策略 |
| :--- | :--- | :--- | :--- | :--- |
| `lab02` | Lab 02 · MLP | `src/viz/examples/lab02.py`（整合 `solutions/labs/02` 主实验，~75 行，去掉绘图与过拟合支线，保留 `SimpleMLP`、`train_one_epoch`、`evaluate`、6000/1000、64 批、5 轮、`history`） | **完整基线**：从磁盘原图到一轮验证的标准闭环 | 必须真实本地 Fashion-MNIST；缺损返回 `422` 绝不合成 |
| `lab03` | Lab 03 · CNN | `src/viz/examples/lab03.py`（整合 `solutions/labs/03` 主实验，~80 行，保留 `train_tf/eval_tf`、`MiniCIFARCNN`、8000/1000、64 批、6 轮、内联训练/验证循环） | **换数据变换与模型**：训练增 `ColorJitter`、三通道 `Normalize`、3 级卷积+池化 + `AdaptiveAvgPool2d(1,1)`、`wd=1e-4`；提供「标出相对 Lab 02 改动」开关 | 有本地 CIFAR-10 用真实数据，否则确定性合成 32×32 RGB（图旁标「模拟图片看形状」） |
| `v1` | V1 · 实机训练 | **直读仓库真实多文件**：默认入口 `scripts/train.py`（定位至 `run_training`）+ `solutions/data/dataset.py`、`solutions/data/transforms.py`、`solutions/models/simple_cnn.py`、`solutions/engine/trainer.py`（点击 `mods[...]` 或文件标签跨文件跳转） | **工程化落地**：自定义懒加载 `Dataset` + `return_path`、平滑反频率类别权重、`ColorJitter/Affine/Erasing`、AMP 与梯度裁剪、Macro-F1 与最佳/最近断点保存 | 有真实 `data/dataset/` 用真实切片，否则临时目录合成 64×64 切片 |

> **离线脚本运行约定**：`src/viz/examples/lab02.py` 与 `lab03.py` 从仓库根目录运行，数据路径相对脚本定位到 `labs/_lab_data`，默认 `download=False`，支持 `--smoke`（1 轮极小样本快速验证）并在缺数据时打印清晰目录提示。

### 1.3 五主站 + 二级子站映射

顶部常驻 **5 主站**（与 V3 十槽追踪视图无缝衔接）：

| 主站 `id` | 短名 | 区段 `zone` | 包含子站 `substeps`（按需在右栏子条切换） | 对应 V3 `trace` 槽位 |
| :--- | :---: | :---: | :--- | :--- |
| `prep` | 准备数据 | `prep` | `raw` 原图 · `dataset` 取样 · `transform` 变换 · `batch` 拼批 | `raw`, `dataset`, `transform`, `batch` |
| `model` | 建模型 | `prep` | `arch` 网络结构（默认无子条，直接看模型定义） | `forward`（静态结构视角） |
| `train` | 训练一批 ↻ | `loop` | `forward` 前向 · `logits` 得分 · `loss` 损失 · `backward` 反传 · `step` 更新 | `forward`, `logits`, `loss`, `backward`, `step` |
| `eval` | 验证 | `eval` | `evaluate` 独立验证（`model.eval()` + `inference_mode()`，不改参数） | `evaluate` |
| `record` | 记录结果 | `eval` | `history` 外层轮次循环与指标/断点记录（纯代码因果，无单批数值图） | `null`（静态流程） |

> 边界标注：主轴仅在 `训练一批 ↻` 处用粗线与回环符号表达「每批重复」，在 `验证` 前用轻量分隔体现「每轮末尾执行、换验证集、不更新参数」。全阶段循环次数由课程与数据状态驱动（Lab 02：`94 批/轮，末批 48 张，共 5 轮`；Lab 03：`125 批/轮，共 6 轮`；V1：`ceil(N/64) 批/轮，共 30 轮`）。

### 1.4 全局维度语义（沿用 V3）

保持 `dim_roles` 与 V3 一致，仅 `B / C / H / W / K` 拥有语义色（`semantic_color: true`），`D`（特征）与 `()`（标量）固定中性灰（`semantic_color: false`）：

- `batch (B)` 批次、`channel (C)` 通道、`height (H)` 高、`width (W)` 宽、`class (K)` 类别、`feature (D)` 特征、`scalar (())` 标量。

---

## §2 交互流程与布局（960×720 基准）

### 2.1 首屏线框（960×720 半屏，与 VS Code 并排）

总外边距 16px，左右栏间距 16px，主体两栏按 **~56% : 44%**（约 `524px + 388px`，右栏最小 `356px`）分配，**整页零滚动**，仅左栏代码与右栏检查器各自内部滚动。

**状态 A：步骤视图（默认首屏 / 点击主站或子站）**
```text
┌ 顶栏 44px ────────────────────────────────────────────────────────────────────┐
│ Muse Dash 教学台   [Lab 02 | Lab 03 | V1]   Lab 02 · 6/6  继续 Lab 03 → [☀/☾] │
├ 步骤条 42px ──────────────────────────────────────────────────────────────────┤
│ (Lab 01 原理) ──●准备数据──●建模型━━◉训练一批↻━━●验证──●记录结果┈┈ (实机推理) │
├────────────────── 左栏：代码窗 (~524px) ──┬───── 右栏：检查器 (~388px) ───────┤
│ lab02.py  [参考 | 我的代码]  [阅读 | 默写] │ 前向 · 得分 · [损失] · 反传 · 更新 │
│ ── § 训练一批 ─────────────────────────── │ ───────────────────────────────── │
│ 42   def train_one_epoch(model, loader,   │ 这一批错了多少？                  │
│ 43       criterion, optimizer, device):   │ 把 64 张图的 10 类得分与正确编号  │
│ 44       model.train()                    │ 对照，算成一个平均损失标量。      │
│ 45       for images, labels in loader:    │                                   │
│ 46           images = images.to(device)   │  [样本: 短靴 ▾] [换一张]          │
│ 47           optimizer.zero_grad()        │  ┌─────────────────────────────┐  │
│ 48           logits = model(images)       │  │         2.314               │  │
│ 49 ● ▸       loss = criterion(logits,     │  │   0 ───●─┆─────────── 5     │  │
│ 50               labels)                  │  │       当前 ln(10)=2.30      │  │
│ 51 ○         loss.backward()              │  └─────────────────────────────┘  │
│ 52           optimizer.step()             │ 本步名字：[logits][labels][loss]  │
│  …（左栏独立纵向滚动，长行软换行保原行号）│ （右栏独立滚动，首屏零裁切）      │
└───────────────────────────────────────────┴───────────────────────────────────┘
```

**状态 B：符号卡（点击左栏高亮符号，例如 `loss`）**
```text
┌────────────────── 左栏：代码窗 ───────────┬───── 右栏：符号卡 ────────────────┐
│ 48           logits = model(images)       │ ← 返回「损失」视图                │
│ 49 ● ▸       [loss] = criterion(logits,   │ loss        Tensor · train_one_epoch│
│ 50               labels)                  │ 把本批 64 张图的误差归约成一个数。 │
│ 51 ○         [loss].backward()            │ 形状  ()  float32 · device · ≥ 0  │
│ 52           optimizer.step()             │ 实测  2.314（单图 2.28 / 基线2.30）│
│ 54 ○         total_loss += [loss].item()  │ ───────────────────────────────── │
│                                           │ 从哪来                            │
│  (左侧槽线连接 L49 实心定义点到 L51/L54   │  ↗ L49 criterion(logits, labels)  │
│   空心使用点；同名跨作用域不误连)          │ 到哪去                            │
│                                           │  ↘ L51 loss.backward()  计算梯度  │
│                                           │  ↘ L54 loss.item()*bs  只记账   │
│                                           │ ───────────────────────────────── │
│                                           │ › 怎么调用（criterion 签名与参数）│
│                                           │ › 常见写错（2 条）                │
│                                           │              [查看本步数值图]     │
└───────────────────────────────────────────┴───────────────────────────────────┘
```

### 2.2 核心交互规则

1. **首屏加载**：并行请求 `GET /api/course` 与 `GET /api/progress`；按 `progress.focus` 打开阶段与入口步骤（默认 `lab02` / `prep`，首开即展示真实 Fashion-MNIST 样本与代码入口）；顶栏右侧提示 `next_task`（「继续 Lab 03 · 图像变换 →」），点击一次直达。
2. **点步骤 / 子站**：左栏平滑滚动，将对应锚点行定位至代码窗上 1/3（不抢用户手动阅读时的滚动：用户自行滚过另一段落时仅轻更新顶部当前站指示，不强制回滚）；右栏切到该步的**步骤视图**并保持当前选中样本。
3. **点代码中的符号**：
   - 左栏描边**同一作用域符号 ID**的所有出现处（写/定义处槽道画实心点 `●`，读/调用处画空心点 `○`）；
   - 右栏切到**符号卡**，展示用途、维度着色形状（附当前追踪批次的实测数值摘要）、`从哪来 / 到哪去` 可点击跳转行，以及默认折叠的「怎么调用」与「常见写错」。
   - **悬停符号**：不做复杂浮层或 AI 式「悬停查看…」提示；仅轻高亮光标下符号（可选极简原生形状角标）。
4. **「参考 | 我的代码」切换**：
   - 默认 `参考`；切换 `我的代码` 仅替换左栏内容，按 AST 作用域/函数名/循环解包位置精确对齐当前行与符号（例如参考 `images, labels` 自动对应学习者 `x, y`）；
   - 若学习者尚未填写（含 TODO / `NotImplementedError`），原样显示其代码与 TODO 提示；若未找到对应代码（`status: "unmapped"`），显示简洁提示「还没找到这一段，切回参考看看」；
   - **「我的代码」模式下自动隐藏实时数值图**，右栏保留静态用途、预期形状、数据流与避坑，底部提供「切回参考看实时数值」按钮；不展示「残留占位行」诊断，不展示来源徽章。
5. **跨文件跳转（V1 阶段）**：
   - 左栏顶条在 V1 下增加紧凑文件标签（`train.py · dataset.py · transforms.py · simple_cnn.py · trainer.py`）；
   - 点击 `scripts/train.py` 中的 `mods["MuseDashWindowDataset"]`、`mods["train_one_epoch"]` 等调用符号，可直接跳转进入对应模块文件，左上角保留「← 回到 train.py L239」返回栈。
6. **阶段改动对照（Lab 03）**：
   - Lab 03 左栏顶条提供轻量开关「标出较 Lab 02 改动」；开启后改动行左侧出现竖条，未变段落柔和淡化，直观展示「只换数据增强和模型类，训练五步核心不变」。
7. **默写模式（`阅读 | 默写`）**：
   - 切到 `默写` 后提供两档遮挡：「挖关键行」（遮挡当前步骤的关键实现行，保留输入输出上下文）与「只留提纲」（整段代码替换为等宽占位条，只保留注释提纲与函数签名）；
   - 点击任意遮挡块可逐块揭开，不提供在线编辑器（鼓励在旁边的 VS Code 空文件中手写）；
   - 右栏同步切为「默写任务 + 自查清单（如批次形状、有限损失、训练改参数、验证不改参数）」，纯前端勾选，不入进度、不执行代码。
8. **胶囊切换与返回**：
   - 点击步骤条左端 `Lab 01 原理` 或右端 `实机推理`，顶部步骤条替换为该胶囊的紧凑问题切换条 + 左上角「← 返回 Lab 02」；
   - 离开时完整恢复返回前的阶段、文件、行号、选中符号与追踪样本。
9. **响应式与键盘**：
   - 全屏（> 1180px）居中限宽只增留白；窄于 `820px` 改为上下分栏（代码窗至少占 52% 高度，检查器在下方可折叠）；
   - 键盘支持：`←/→` 在主站/子站间移动（聚焦输入框/下拉框时不拦截），`Esc` 从符号卡回到步骤视图或退出胶囊，`R` 手动同步进度。

---

## §3 视觉与文案原则（具体视觉规范另出）

具体色板、字号梯度、间距数值与动效参数由 Claude 与 Gemini 在后续 `docs/viz-v4/visual-spec.md` 中定义；本契约仅锁定必须遵守的硬原则：

1. **不拥挤、主次分明**：同屏仅一个视觉主角（步骤视图的主角是那张数据图；符号卡的主角是形状 + 数据流）；禁止给每个小区块套边框/卡片底色，靠留白、字重与细分隔线建立层级。
2. **颜色克制**：界面主体保持中性石墨色系，**彩色只用于 `B / C / H / W / K` 五种维度语义**（以及首层梯度热力图的正负发散色）；按钮、选中态、步骤高亮绝不使用维度色。深浅两套主题均须通过人工截图审查。
3. **代码易读**：左栏使用离线系统等宽字体，**长行软换行并保留原行号**，绝不在 960px 下强迫整页横滚；仅高亮当前锚点行与选中符号的同作用域出现处。
4. **零 AI 元注释（强制机检）**：全站 UI 与接口文案禁止出现以下词组：「独立样例」「学习者代码」「参考实现运行中」「悬停查看」「降级」「回退」「残留占位行」。凡需说明限制之处（如模拟图片、未训练权重），必须用自然人话（例如「用模拟图片看形状」「演示模型还没训练，猜错很正常」）。
5. **文案预算（强制机检）**：
   - 符号 `what` ≤ 40 字；步骤 `question` ≤ 22 字、`summary` ≤ 50 字；每条 `pitfall`（错误写法 + 后果合计）≤ 60 字；`to_links[].why` ≤ 18 字；
   - 符号卡默认仅展开前 3 块（用途、形状/实测、数据流），「怎么调用」与「常见写错」默认折叠。

---

## §4 胶囊详细设计（初学者能直接看懂）

两个胶囊均复用「左代码 + 右交互」的双栏布局，只用参考代码与固定数据，**绝不执行学习者代码、绝不截屏、绝不发键**。

### 4.1 左胶囊：`Lab 01 原理`（3 个独立问题）

| 问题 Tab | 关联代码（左栏） | 探针 `probe_id` | 右栏交互设计 |
| :--- | :--- | :--- | :--- |
| **1. 像素为何要换轴？** | `lab01_layout`（`raw_batch` + `preprocess_batch`，~12 行） | `lab01_preprocess` | 展示两张 96×96 合成图（`hit`/`hold`）及 `(1, 2, 3, 3)` 微样本像素 `[0, 1, 2]`（RGB `[51, 102, 255]` → `[0.2, 0.4, 1.0]`）；用维度配色连线对照 `permute(0, 3, 1, 2)` 前后各轴位置，说明为何不能用 `reshape`。 |
| **2. 一步训练怎么算？** | `lab01_fit`（无噪声 128 点手写 SGD 闭环，~18 行；注记与 notebook 加噪版差异） | `lab01_autograd`（帧 `fit`） | **四步因果分步器（前向 → 算误差 → 求导 → 更新）+ 0–200 步收敛滑块**，逐一拆解学习者截图里的 4 个困惑（见下表）。 |
| **3. 为何二次反传变 6？** | `lab01_accum`（独立标量 `demo = tensor([1.0], requires_grad=True)` 两次 `(3 * demo).backward()`，~10 行） | `lab01_autograd`（帧 `accumulate`） | 交互对比实验（见下表第 5 行），**绝不与 `w.grad` 混淆**，并直接回链训练脚本的 `optimizer.zero_grad()`。 |

**Autograd 胶囊对学习者截图 5 大困惑的逐一解答（验收必查）**：

| # | 学习者截图困惑 | 画面呈现 | 人话讲解与精确算式（全部由后端真实计算返回） |
| :-: | :--- | :--- | :--- |
| 1 | **预测为何全 0？**（`prediction (128,1) min/mean/max = 0`） | 散点图画 128 个点 `(x, 3.5x - 1.2)` 与一条贴着 `y = 0` 的水平预测线；标出代表点 `x = 2.0`（目标 `5.8` vs 预测 `0.0`）。 | 刚开始故意设 `w = 0, b = 0`，不管 `x` 是多少，`x * 0 + 0` 都是 `0`，所以预测线水平贴在 0 上。 |
| 2 | **loss 18.03 是什么？** | 从每个目标点向预测线画竖直残差线；高亮 `x = 2.0` 处竖线长 `5.8`（平方 `33.64`）。 | `loss = 18.0306` 是 128 条竖线长度平方的平均值（均方误差 MSE），用来把整批点的总偏差压成一个数。 |
| 3 | **w.grad = −9.48 是什么意思？** | 并排/切换小图：固定 `b = 0` 时 `loss` 随 `w` 变化的抛物线，在 `w = 0` 处画向下倾斜的切线，标出斜率 `-9.4803`（同时展示 `b.grad = +2.4000`）。 | 斜率是负的，说明往右增大一点 `w`，`loss` 就会下降；斜率绝对值越大，这个方向越陡。公式为 `mean(2 * (pred - y) * x)`。 |
| 4 | **更新后 w 为何是 0.474？** | 点击「走 1 步」展开算式，预测直线立刻绕原点抬起，残差缩短，`loss` 从 `18.0306` 降到 `13.5674`；随后可拖 0–200 步滑块看直线完全贴合（`w ≈ 3.50, b ≈ -1.20, loss ≈ 0`）。 | 沿负梯度走一小步（学习率 `lr = 0.05`）：`w = 0 - 0.05 × (-9.4803) = 0.4740`，`b = 0 - 0.05 × 2.4000 = -0.1200`。注明这是手写 SGD，AdamW 会另用动量与自适应步长。 |
| 5 | **二次反传为何变成 6？** | 切至问题 3 独立小实验：`demo = tensor([1.0], requires_grad=True)`，每次 `(3 * demo).backward()` 贡献恒为 `3`。提供两按钮：「直接再算」显示 `已有 3 + 本次 3 = 6`；「清零再算」显示 `0 + 3 = 3`。 | PyTorch 默认把每次 `.backward()` 算出的梯度**累加**到 `.grad` 里（`demo` 值仍是 `1.0`，累加的是 `demo.grad`）。所以训练循环每批开头必须调用 `optimizer.zero_grad()`。 |

### 4.2 右胶囊：`实机推理`（2 个独立问题）

| 问题 Tab | 关联代码（左栏） | 探针 `probe_id` | 右栏交互设计 |
| :--- | :--- | :--- | :--- |
| **1. 一帧画面怎么变两行得分？** | 直读 `src/engine/evaluator.py`（`_crop_to_tensor`、`predict`） | `v1_live_perception` | 1280×720 合成帧标出上轨 `(320,200,96,96)` 与下轨 `(320,430,96,96)` 框 → 点击切换上下轨 → 显示 `96×96` 裁块、`BGR→RGB`、缩放并拼成 `(2, 3, 64, 64)` → `(2, 4)` 两行 4 类概率条（每行和为 1）。直说「演示模型还没训练，概率接近 25% 猜错很正常」。 |
| **2. 持续 hold 会每帧连按吗？** | 直读 `src/controller/v1_rule_controller.py`（`decide`） | `v1_live_controller` | 真实 `V1RuleController` 回放 7 帧预设序列（0–96 ms），支持单步前进/点击帧号；每帧列「预设两轨输入 → 控制器记忆（更新前/后：`is_holding` / `hold_miss_frames` / `gear_latched`）→ 动作 → 原因」。明确说明输入是预设场景，不接在未训练随机预测后，不截屏不发键。 |

---

## §5 后端契约与数据结构（GPT 直接实现蓝图）

### 5.1 路由总览与安全边界

| 方法 | 路由 | 频率 | 用途 |
| :--- | :--- | :--- | :--- |
| `GET` | 静态白名单（`/`、`/styles.css`、`/app.js`、`/css/*.css`、`/js/**/*.js`） | 首次加载 | 零构建原生 ES Module 前端（严禁目录通配） |
| `GET` | `/api/course` | 首次加载 1 次（与 `progress` 并行） | 纯静态 V4 课程骨架、维度角色、共享 API 词条、五主站/子站、符号说明与默写配置 |
| `GET` | `/api/progress` | 加载 / 按 `R` / 窗口聚焦 | 实时 AST 扫描 28 项任务、`revision` 指纹、数据状态、`focus`、`next_task`、步骤进度 |
| `GET` | `/api/code` | 切阶段 / 切文档 / 切模式 | 按注册表安全读取参考脚本、V1 源码或学习者对齐片段，返回 AST 坐标、出现处、改动行与默写遮挡区间 |
| `POST` | `/api/trace` | 切训练阶段或换样本 | 仅运行参考实现（CPU 单线程），返回 10 槽可视化数据 + 按作用域符号 ID 索引的实时数值摘要 |
| `POST` | `/api/probe` | 进入胶囊或切换胶囊问题 | 仅运行参考实现（4 个探针），返回结构化帧数据与 PNG data URL |
| — | `GET /api/snippet` | **已删除** | 返回 `404 not_found` |

**安全与解析硬约束（全套继承 V3，不可放宽）**：
1. 仅允许绑定 `127.0.0.1`；必须存在且仅存在一个 `Host` 请求头，小写精确匹配 `127.0.0.1:<port>` 或 `localhost:<port>`（否则 `403 forbidden_host`）。
2. 若带 `Origin` 头，必须单值精确匹配 `http://127.0.0.1:<port>` 或 `http://localhost:<port>`（否则 `403 forbidden_origin`）；绝不返回任何 `Access-Control-Allow-*` 头。
3. 所有响应附 `Cache-Control: no-store` 与 `X-Content-Type-Options: nosniff`；JSON 序列化强制 `allow_nan=False`。
4. `POST` 仅接受单值 `Content-Type: application/json`（`415`）；拒绝 `Transfer-Encoding`、非法 `Content-Length`（`400`）；请求体上限 `16384` 字节（`413`）；UTF-8 严格解码；`object_pairs_hook` 拒绝重复键（`400 duplicate_key`）；拒绝非对象根、未知字段（`400 unknown_field`）、以 `bool` 冒充 `int`（`type(v) is int`）。
5. 统一错误体：`{"code": "<machine_code>", "error": "<面向学习者的中文提示>"}`（`409` 额外附 `"current_revision": "<rev>"`）。严禁回显绝对磁盘路径、Python Traceback 或原始异常文本。
6. `revision`：覆盖全部注册的参考脚本、V1 源码、`solutions/`、`labs/`、`src/` 教学文件、`configs/v1_train.yaml` 以及 Fashion-MNIST / CIFAR-10 / V1 数据目录时间戳。`/api/code`、`/api/trace`、`/api/probe` 计算前后校验 `revision`，不匹配返回 `409 revision_stale`；所有计算共享进程内 `_COMPUTE_LOCK`（超时 `503 busy`）与版本化 LRU 缓存。
7. 路径防护：所有文件读取走服务端静态注册表 + `resolve().is_relative_to(...)` 校验，禁止任何用户输入路径与符号链接逃逸（`403 forbidden_path`）。

---

### 5.2 `GET /api/progress`

无查询参数（若带未知参数返回 `400`）。

```json
{
  "schema_version": 4,
  "revision": "a123456789bc",
  "scanned_at": "2026-12-16T13:50:00+00:00",
  "focus": { "stage": "lab02", "step": "prep", "substep": "raw" },
  "next_task": {
    "stage": "lab03",
    "step": "prep",
    "substep": "transform",
    "label": "继续 Lab 03 · 图像变换"
  },
  "stage_summary": {
    "lab02": { "done": 6, "total": 6, "status": "completed", "label": "Lab 02 · 6/6" },
    "lab03": { "done": 0, "total": 4, "status": "upcoming", "label": "Lab 03 · 0/4" },
    "v1":    { "done": 0, "total": 6, "status": "upcoming", "label": "V1 · 0/6" }
  },
  "step_status": {
    "lab02": { "prep": "completed", "model": "completed", "train": "completed", "eval": "completed", "record": "ready" },
    "lab03": { "prep": "ready", "model": "upcoming", "train": "ready", "eval": "ready", "record": "ready" },
    "v1":    { "prep": "upcoming", "model": "upcoming", "train": "upcoming", "eval": "upcoming", "record": "ready" }
  },
  "data_status": {
    "lab02": { "mode": "real", "available": true, "batches": 94, "last_batch_size": 48, "note": "本地 Fashion-MNIST（6000 训练 / 1000 验证）" },
    "lab03": { "mode": "synthetic", "available": false, "batches": 125, "last_batch_size": 64, "note": "用模拟图片看形状（未找到本地 CIFAR-10）" },
    "v1":    { "mode": "synthetic", "available": false, "batches": null, "last_batch_size": null, "note": "用模拟图片看形状（尚未采集实机切片）" }
  },
  "warnings": {
    "lab02.prep": null
  },
  "tasks": {
    "fashion_dataset": { "status": "completed", "note": "已找到实现。" }
  }
}
```

> 规则：`tasks` 保留全部 28 个 `scanner.py` 任务 ID；`focus` 选 `lab02 → lab03 → v1` 首个含 `in_progress` 的阶段，否则最后一个含 `completed` 的阶段，否则 `lab02`，落在该阶段 `prep`/`raw`；`next_task` 为首个有未完成任务的阶段起点（Lab 03 全未开始时指向 `prep`/`transform` 并标「继续 Lab 03 · 图像变换」）。`scan_progress()` 保留 `prune_unreachable` 逻辑，Lab 02 正确计 `6/6`；前端不展示 `residual_placeholders`。

---

### 5.3 `GET /api/course`

纯静态课程元数据，无查询参数（不依赖 `revision`，启动时与 `/api/progress` 并行拉取）。

```json
{
  "schema_version": 4,
  "dim_roles": {
    "batch":   { "symbol": "B",  "label": "批次", "semantic_color": true },
    "channel": { "symbol": "C",  "label": "通道", "semantic_color": true },
    "height":  { "symbol": "H",  "label": "高",   "semantic_color": true },
    "width":   { "symbol": "W",  "label": "宽",   "semantic_color": true },
    "class":   { "symbol": "K",  "label": "类别", "semantic_color": true },
    "feature": { "symbol": "D",  "label": "特征", "semantic_color": false },
    "scalar":  { "symbol": "()", "label": "标量", "semantic_color": false }
  },
  "apis": {
    "torch.nn.CrossEntropyLoss": {
      "sig": "nn.CrossEntropyLoss(weight=None, reduction='mean')",
      "params": [
        { "name": "input (logits)", "desc": "形状 [B, K] 的原始未归一化得分", "used_in": ["lab02", "lab03", "v1"] },
        { "name": "target (labels)", "desc": "形状 [B] 的 int64 类别编号", "used_in": ["lab02", "lab03", "v1"] },
        { "name": "weight", "desc": "各类损失权重，用于缓解类别不平衡", "used_in": ["v1"] },
        { "name": "reduction", "desc": "默认 'mean'，对整批求平均标量", "used_in": [] }
      ],
      "pitfalls": [
        { "wrong": "先把 logits 做 softmax 再传进去", "why": "交叉熵内部已含 log_softmax，重复计算会扭曲梯度。" },
        { "wrong": "把 labels 写成 float32 或 [B, 1]", "why": "要求一维 int64 类号 [B]，否则直接报类型或维度错。" }
      ]
    }
  },
  "stages": [
    {
      "id": "lab02",
      "title": "Lab 02 · MLP",
      "short_label": "Lab 02",
      "subtitle": "Fashion-MNIST 28×28 灰度 10 分类",
      "compare_base": null,
      "classes": ["T 恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"],
      "classes_en": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
      "default_seed": 42,
      "batch_size": 64,
      "epochs": 5,
      "expected_batches": 94,
      "last_batch_size": 48,
      "documents": [
        { "id": "main", "title": "lab02.py", "default": true }
      ],
      "steps": [
        {
          "id": "train",
          "short": "训练一批",
          "zone": "loop",
          "default_substep": "loss",
          "progress_ids": ["cross_entropy", "train_loop"],
          "substeps": [
            {
              "id": "loss",
              "short": "损失",
              "doc": "main",
              "anchor": "train.loss",
              "question": "这一批错了多少？",
              "summary": "把 64 张图的 10 类原始得分和正确类号对照，算成一个平均损失。",
              "view_kind": "loss_scalar",
              "trace_key": "loss",
              "key_symbols": ["train.logits", "train.labels", "main.criterion", "train.loss"],
              "exercise": {
                "mask_anchors": ["train.loss"],
                "prompt": "用 criterion 计算当前批次的平均标量损失。",
                "checks": [
                  "直接传未做 softmax 的 logits（形状 [B, 10]）",
                  "labels 为 int64 一维张量（形状 [B]）",
                  "得到的 loss 是 0 维标量且数值有限"
                ]
              }
            }
          ]
        }
      ],
      "symbols": {
        "train.loss": {
          "id": "train.loss",
          "name": "loss",
          "kind": "value",
          "scope": "train_one_epoch",
          "doc": "main",
          "defined_anchor": "train.loss",
          "what": "整批 64 张图的平均交叉熵误差，是一个带计算图的标量。",
          "type_label": "Tensor",
          "dims": [],
          "dtype": "float32",
          "device": "device",
          "constraint": "非负标量，初态约 ln(10) ≈ 2.30",
          "from_links": [
            { "anchor": "train.loss", "symbol": "main.criterion", "label": "criterion(logits, labels)" }
          ],
          "to_links": [
            { "anchor": "train.backward", "symbol": "train.loss", "why": "沿计算图求参数梯度" },
            { "anchor": "train.accumulate", "symbol": "train.total_loss", "why": "取标量值乘以批大小记账" }
          ],
          "api_ref": "torch.nn.CrossEntropyLoss",
          "call_args": [
            { "param": "input", "value_expr": "logits", "symbol": "train.logits" },
            { "param": "target", "value_expr": "labels", "symbol": "train.labels" }
          ],
          "effects": [],
          "pitfalls": [
            { "wrong": "loss = criterion(logits, labels).item()", "why": "提前转成 Python 数会断开计算图，无法 backward()。" }
          ],
          "view_step": "train",
          "view_substep": "loss"
        }
      }
    }
  ],
  "capsules": [
    {
      "id": "lab01",
      "side": "left",
      "short_label": "Lab 01 原理",
      "title": "前置原理 · 张量与自动求导",
      "questions": [
        { "id": "layout", "short": "像素换轴", "question": "像素为何要换轴？", "doc": "layout", "probe_id": "lab01_preprocess", "frame": "layout" },
        { "id": "fit", "short": "一步训练", "question": "预测为何全 0、梯度 −9.48 怎么来的？", "doc": "fit", "probe_id": "lab01_autograd", "frame": "fit" },
        { "id": "accumulate", "short": "梯度累加", "question": "为什么第二次反传变成 6？", "doc": "accumulate", "probe_id": "lab01_autograd", "frame": "accumulate" }
      ],
      "documents": [
        { "id": "layout", "title": "lab01_layout.py" },
        { "id": "fit", "title": "lab01_autograd.py" },
        { "id": "accumulate", "title": "lab01_accumulate.py" }
      ],
      "symbols": {}
    },
    {
      "id": "live",
      "side": "right",
      "short_label": "实机推理",
      "title": "训练之后 · 实机推理与控制",
      "questions": [
        { "id": "perception", "short": "双轨推理", "question": "一帧画面怎么变两行得分？", "doc": "evaluator", "probe_id": "v1_live_perception", "frame": "lanes" },
        { "id": "controller", "short": "规则控制", "question": "持续看到 hold 会每帧连按吗？", "doc": "controller", "probe_id": "v1_live_controller", "frame": "timeline" }
      ],
      "documents": [
        { "id": "evaluator", "title": "src/engine/evaluator.py" },
        { "id": "controller", "title": "src/controller/v1_rule_controller.py" }
      ],
      "symbols": {}
    }
  ]
}
```

> **符号覆盖契约**：
> - `symbols` 必须覆盖每个脚本/默认路径文档中全部教学相关变量、形参、解包项、循环变量、函数定义、类定义与库调用（白名单仅豁免 `print`、`range`、`len`、`int`、`float`、`str`、`dict`、`list`、`tuple`、`Path` 等 Python 内置通用名）。
> - `kind` 枚举：`"value" | "function" | "module" | "class" | "param"`。
> - 非张量对象（如 `DataLoader`、`AdamW`、`history`）：`dims: null`、`dtype: null`、`device: null`，在 `type_label` + `what` + `effects` 中讲清类型、生命周期与可变状态（例如 `optimizer.step()` 明确标注 `effects: ["原地修改 model 所有参数的数值，无返回值"]`）。

---

### 5.4 `GET /api/code`

**查询参数**（白名单严格校验，不得有多余键或重复键）：
- `stage`（必填）：`lab02 | lab03 | v1 | lab01 | live`
- `doc`（必填）：该阶段在 `/api/course` 中注册的 `documents[].id`
- `mode`（可选，默认 `reference`）：`reference | learner`
- `step`（`mode=learner` 且阶段为 notebook 或分文件映射时建议传入；`reference` 可选）：主站或子站 ID，用于返回对应焦点锚点
- `revision`（可选）：若传入且与当前版本不符，返回 `409 revision_stale`

**响应示例（`reference` 模式）**：
```json
{
  "schema_version": 4,
  "revision": "a123456789bc",
  "stage": "lab02",
  "doc": "main",
  "mode": "reference",
  "file": "src/viz/examples/lab02.py",
  "cell": null,
  "start_line": 1,
  "status": "ok",
  "focus_anchor": "train.loss",
  "text": "import torch\n...",
  "sections": [
    { "id": "prep", "title": "准备数据", "start_line": 1, "end_line": 18, "outline_lines": [1, 7, 14] },
    { "id": "train", "title": "训练一批", "start_line": 42, "end_line": 58, "outline_lines": [42, 45] }
  ],
  "anchors": {
    "train.loss": { "line": 49, "end_line": 50, "col": 8, "end_col": 42 }
  },
  "occurrences": [
    { "symbol": "train.loss", "line": 49, "col": 8, "end_line": 49, "end_col": 12, "role": "write" },
    { "symbol": "train.loss", "line": 51, "col": 8, "end_line": 51, "end_col": 12, "role": "read" },
    { "symbol": "train.loss", "line": 54, "col": 22, "end_line": 54, "end_col": 26, "role": "read" }
  ],
  "cross_links": [
    { "line": 239, "col": 24, "end_col": 48, "target_doc": "trainer", "target_anchor": "trainer.train_one_epoch" }
  ],
  "changed_lines": [],
  "mask_ranges": {
    "train.loss": [{ "start_line": 49, "end_line": 50 }],
    "section.train": [{ "start_line": 44, "end_line": 58 }]
  },
  "todo_lines": []
}
```

**关键实现约定（GPT 须严格遵守）**：
1. **坐标语义**：`line` / `end_line` 均为相对 `text` 的 1-based 行号；`col` / `end_col` 均为 0-based、左闭右开的 **UTF-16 代码单元偏移**（Python AST 的 `col_offset` 为 UTF-8 字节偏移，服务端必须按 `len(line_bytes[:byte_col].decode("utf-8").encode("utf-16-le")) // 2` 转换，确保含中文注释/字符串的同行坐标在 JS 中零偏移）。
2. **AST 定位**：服务端按私有注册表 `(stage, doc, anchor) → (file, scope_path, ast_matcher)` 动态解析行号与符号出现处，**严禁硬编码行号**，**严禁字符串全文替换**。
3. **`learner` 模式对齐规则**：
   - Notebook（Lab 02/03）：按函数/符号名反向搜索最新代码单元（学习者插入或移动单元不失效），在函数/循环内通过 AST 结构定位（如 `for <a, b> in loader:` 自动将学习者的 `x, y` 映射到参考锚点），仅在唯一匹配时返回 `occurrences` 与 `focus_anchor`；
   - `status` 取值：`"ok"`（已定位）、`"stub"`（存在 `TODO` 或可达 `NotImplementedError`）、`"unmapped"`（未找到匹配实现，此时 `text: ""`, `focus_anchor: null`, `anchors: {}`, `occurrences: []`）；
   - 仓库共享文件（如 `scripts/train.py`、`src/engine/evaluator.py`、`src/controller/v1_rule_controller.py`）在 `learner` 与 `reference` 模式共用同一文件；
   - 前端一律使用 `textContent` / 文本节点切分渲染代码，严禁 `innerHTML` 拼接源码。
4. **`changed_lines`（Lab 03 对比 Lab 02）**：服务端通过逐段结构化 diff 计算 `lab03.py` 相对 `lab02.py` 变动的行号数组（1-based），前端只在用户开启「标出较 Lab 02 改动」时着色。

---

### 5.5 `POST /api/trace`

**请求体**（仅允许以下字段）：
```json
{
  "stage": "lab02",
  "pick": { "by": "class", "value": 9 },
  "seed": 42,
  "revision": "a123456789bc"
}
```
- `stage`：`lab02 | lab03 | v1`；`pick.by`：`class | index | random`（`random` 时 `value` 必须为 `null`，其余必须为严格 `int` 且在合法范围内）；`seed`：`0 <= seed <= 2147483647`；`revision` 必校验。

**响应体**：
```json
{
  "schema_version": 4,
  "revision": "a123456789bc",
  "stage": "lab02",
  "data_mode": "real",
  "seed": 42,
  "elapsed_ms": 14.2,
  "sample": {
    "index": 12,
    "label": 9,
    "label_name": "短靴",
    "label_en": "Boot",
    "selected_pos": 7,
    "split": "train",
    "subset_size": 6000,
    "class_count_in_subset": 603
  },
  "steps": {
    "raw": {}, "dataset": {}, "transform": {}, "batch": {},
    "forward": {}, "logits": {}, "loss": {}, "backward": {},
    "step": {}, "evaluate": {}
  },
  "symbol_values": {
    "train.images": { "shape": [64, 1, 28, 28], "dtype": "float32", "min": -1.0, "max": 1.0, "summary": "64 张归一化灰度图，范围 -1.00 … 1.00" },
    "train.labels": { "shape": [64], "dtype": "int64", "min": 0, "max": 9, "summary": "64 个类别编号（0–9）" },
    "train.logits": { "shape": [64, 10], "dtype": "float32", "min": -0.31, "max": 0.29, "summary": "每张图 10 个未归一化原始得分" },
    "train.loss":   { "shape": [], "dtype": "float32", "value": 2.314, "summary": "整批平均损失 2.314（均匀猜测基线 2.303）" }
  }
}
```
- **核心变更**：
  1. 彻底移除 `origins`、`summary_badges` 与所有学习者代码加载/执行逻辑；
  2. 参考模型与训练函数改从 `src/viz/examples/lab02.py`、`lab03.py` 及 `solutions/` 加载（保留 V3 的单次 `model.train()` hook 截获 + 恢复 RNG/BN buffers 同掩码复算 `loss_after` + 独立验证批 `params_unchanged` 校验）；
  3. 保留 `steps` 内 10 个槽位的全部字段与图像格式，使 V3 的 10 个高质量视图渲染器零重写直接复用；
  4. 新增 `symbol_values` 字典，按作用域符号 ID 返回实测形状、数值范围与一句话实时摘要，直接供右栏「符号卡」消费。

---

### 5.6 `POST /api/probe`

**请求体**（移除旧 `mode` 字段，仅允许 `probe_id` 与可选 `revision`）：
```json
{ "probe_id": "lab01_autograd", "revision": "a123456789bc" }
```
仅允许 4 个探针 ID：`lab01_preprocess`、`lab01_autograd`、`v1_live_perception`、`v1_live_controller`（其余返回 `400 bad_request`）。

**统一响应包络**：
```json
{
  "schema_version": 4,
  "revision": "a123456789bc",
  "probe_id": "lab01_autograd",
  "frames": [ ... ],
  "images": [ { "id": "...", "label": "...", "data_url": "data:image/png;base64,..." } ]
}
```

**4 个探针的帧数据结构（精确固定）**：

1. **`lab01_preprocess`**：
   - `frames: [{ "id": "layout", "values": { "before_shape": [2, 96, 96, 3], "after_shape": [2, 3, 96, 96], "spot_shape_in": [1, 2, 3, 3], "spot_shape_out": [1, 3, 2, 3], "index_in": [0, 1, 2], "index_out": [0, 1, 2], "rgb_in": [51, 102, 255], "rgb_out": [0.2, 0.4, 1.0], "matches": true } }]`
   - `images`: 两张原始合成图（`hit`、`hold`）与 NCHW 重建验证图。
2. **`lab01_autograd`**：
   - 帧 1 `id: "fit"`：
     ```json
     {
       "id": "fit",
       "values": {
         "lr": 0.05,
         "true_w": 3.5,
         "true_b": -1.2,
         "x": [-2.0, "...共128项...", 2.0],
         "y": [-8.2, "...共128项...", 5.8],
         "highlight_index": 127,
         "parabola_b0": {
           "w_grid": [-1.0, "...共41个采样点...", 6.0],
           "loss_grid": [ "...对应 fixed b=0 的 MSE..." ]
         },
         "steps": [
           { "step": 0, "w": 0.0, "b": 0.0, "loss": 18.030552, "w_grad": -9.480315, "b_grad": 2.4 },
           { "step": 1, "w": 0.474016, "b": -0.12, "loss": 13.567438, "w_grad": -8.196556, "b_grad": 2.16 },
           { "step": 5, "w": "...", "b": "...", "loss": "...", "w_grad": "...", "b_grad": "..." }
         ]
       }
     }
     ```
     注：`steps` 包含 `step = 0, 1` 及 `5, 10, 15, ..., 200` 共 **42 帧**，全部由真实 PyTorch 手写 SGD 循环一次计算返回（无需前端算微分；某步直线预测值由前端直接按 `w * x[i] + b` 绘制，省去传输 42×128 个重复预测数组）。
   - 帧 2 `id: "accumulate"`：
     ```json
     {
       "id": "accumulate",
       "values": {
         "demo_value": 1.0,
         "factor": 3.0,
         "first_grad": 3.0,
         "added_grad": 3.0,
         "without_clear": 6.0,
         "with_clear": 3.0,
         "demo_value_after": 1.0
       }
     }
     ```
3. **`v1_live_perception`**：
   - `frames: [{ "id": "lanes", "values": { "frame_shape": [720, 1280, 3], "batch_shape": [2, 3, 64, 64], "classes": ["empty", "hit", "gear", "hold"], "boxes": [{ "lane": "upper", "x": 320, "y": 200, "width": 96, "height": 96, "simulated": "hit" }, { "lane": "lower", "x": 320, "y": 430, "width": 96, "height": 96, "simulated": "hold" }], "logits": [[...], [...]], "probs": [[...], [...]], "trained_weights": false } }]`
   - `images`: `frame`（640×360 预览）、`upper_crop`（96×96）、`lower_crop`（96×96）。
4. **`v1_live_controller`**：
   - `frames: [{ "id": "timeline", "values": { "config": { "confidence_threshold": 0.65, "hold_release_grace_frames": 2, "hit_cooldown_ms": 110.0, "gear_avoid_cooldown_ms": 180.0 }, "rows": [ { "timestamp_ms": 0, "upper": "hit", "lower": "empty", "state_before": { "upper_holding": false, "lower_holding": false, "lower_miss": 0, "upper_gear_latched": false }, "state_after": { "..." }, "actions": [{ "lane": "upper", "key": "f", "action": "tap", "reason": "upper:hit" }], "explain": "上轨首次检测到 hit 且不在冷却期，短按 f 键。" } ] } }]`
   - 注：`rows` 由真实 `V1RuleController` 逐步执行前后快照其 `_states` 得到，确保与控制器源码严格一致。

---

## §6 模块保留、新增与删除清单

### 6.1 后端（`src/viz/` 与 `scripts/viz_pipeline.py`）

| 动作 | 路径 | 职责与变更说明 |
| :---: | :--- | :--- |
| **新增** | `src/viz/examples/lab02.py` | 可独立运行的 Lab 02 完整参考脚本（含 `--smoke`，默认 `download=False`，离线路径定位到 `labs/_lab_data`） |
| **新增** | `src/viz/examples/lab03.py` | 可独立运行的 Lab 03 完整参考脚本（保留内联循环与 `MiniCIFARCNN`，支持 `--smoke`） |
| **新增** | `src/viz/examples/lab01_snippets.py` | Lab 01 三个胶囊问题对应的精简参考代码片段（`layout` / `fit` / `accumulate`） |
| **新增** | `src/viz/sources.py` | 私有文件注册表、AST 作用域符号出现处扫描、UTF-8→UTF-16 列号换算、`learner` 对齐映射、`changed_lines` 与 `mask_ranges` 计算（供 `/api/code`） |
| **重写** | `src/viz/course.py` | 保留路径常量、`TASKS`（28 项）与 `ROLES`（7 维度角色）；删除 `SNIPPET_REGISTRY`、`SLOTS`、`NODES`、`APIS` 旧 6 层内容；改为 V4 课程骨架（`apis` + `stages` 五主站/子站 + 作用域 `symbols` + `exercises` + `capsules`） |
| **修改** | `src/viz/progress.py` | 保留 `ApiError`、`revision()`、`check_revision()`、`data_status()`、`v1_config()`、`fashion_files()`；扩展 `revision()` 覆盖 `src/viz/examples/` 与 V1 源码；输出 `schema_version: 4` 与 `step_status` / `focus` / `next_task`；**删除 `get_snippet()`** |
| **修改** | `src/viz/tracer.py` | 保留 IDX 严格读取器、合成图生成、单次 `model.train()` hook 自洽计算、同掩码 `loss_after` 复算、独立验证批与 10 槽图像数据；**改从 `examples/lab02.py`、`examples/lab03.py`、`solutions/` 加载参考定义**；新增 `symbol_values`；**彻底删除学习者代码执行、`_origins`、混合降级重跑、`summary_badges` 及对 `prober` 私有函数的依赖** |
| **精简** | `src/viz/prober.py` | 仅保留 4 个参考探针（`lab01_preprocess`、`lab01_autograd`、`v1_live_perception`、`v1_live_controller`），按 §5.6 返回结构化帧；**删除 8 个训练探针、全部 `mode="learner"/"auto"` 执行分支、PIL 通用柱图与裸张量摘要卡逻辑** |
| **保留** | `src/viz/scanner.py` | 基本保持不动（继续产出 28 项任务状态与 `prune_unreachable` 判定） |
| **修改** | `src/viz/server.py` | 保留全部安全边界与 `_COMPUTE_LOCK`；将 `/api/snippet` 改为 `/api/code`；`/api/probe` 去掉 `mode` 参数校验；同步更新 `_STATIC_FILES` 白名单 |
| **保留** | `scripts/viz_pipeline.py` | 入口与参数不变（终端提示保持准确） |

### 6.2 前端（`src/viz/web/`）

| 动作 | 路径 | 说明 |
| :---: | :--- | :--- |
| **保留复用** | `css/tokens.css`、`js/shape.js`、`js/views/{image_raw,transform_compare,batch_stack,flatten_mlp,fmap_strip,logits_bars,loss_scalar,grad_panel,param_delta,eval_branch}.js` | V3 维度配色 token、形状渲染器及 10 个核心数值视图渲染器完整复用，按 V4 右栏宽度做自适应微调 |
| **新增** | `js/code_pane.js` | 左栏代码阅读器：软换行保原行号、作用域出现处高亮、槽道定义/使用点连线、Lab 03 改动竖条、V1 跨文件链接、`阅读/默写` 遮挡与点击揭开 |
| **新增** | `js/inspector.js` | 右栏双态检查器：步骤问题视图（集成 `views/*` 与轻样本选择器）+ 符号因果卡（用途、形状、实测摘要、上下游跳转、折叠调用与避坑）+ 默写自查清单 |
| **新增** | `js/step_bar.js` | 顶部 5 主站细版地铁线 + 左右胶囊入口 + 胶囊问题替换条 |
| **新增** | `js/views/capsule_autograd.js`、`js/views/capsule_layout.js`、`js/views/capsule_live.js` | 3 个专为初学者重写的交互胶囊视图（拟合散点+残差+抛物线切线+0–200 步滑块+独立 `3→6` 对比；NHWC↔NCHW 维度连线；双轨 ROI 概率+7 帧控制器状态机时间轴） |
| **重写** | `index.html`、`css/layout.css`、`css/components.css`、`app.js`、`js/api.js`、`js/store.js`、`js/views/index.js` | 适配 960×720 零整页滚动双栏布局、并行加载、请求序号防串图、`409` 自动重同步 |
| **删除** | `js/axis.js`、`js/detail.js`、`js/trace_bar.js`、`js/views/probe_view.js` | 被 V4 新组件替代 |

---

## §7 测试计划与可验证验收标准

### 7.1 自动化测试计划（重写 `tests/test_viz.py`）

1. **参考脚本与课程契约完整性**：
   - `src/viz/examples/lab02.py --smoke` 与 `lab03.py --smoke` 在临时离线夹具上均可跑通 1 轮（验证末批 48 张 / 参数更新 / 验证不改参数 / `history` 结构）；
   - `GET /api/course` 遍历所有阶段、文档、主站、子站、锚点、符号、API 引用与默写配置，断言零悬空引用；
   - AST 覆盖检查：两份参考脚本及 V1 默认路径中每个用户定义名与关键调用均有对应作用域符号卡（或在显式白名单内），无多余死卡。
2. **AST 坐标、对齐与多语言边界**：
   - 专门夹具覆盖：含中文注释/字符串的同行 UTF-16 列号精确对齐、`train_one_epoch` 与 `evaluate` 同名变量作用域隔离、Notebook 插入/移动单元定位、学习者重命名循环变量（`x, y`）、TODO/stub 识别、`unmapped` 降级、`return` 后不可达 `raise`（Lab 02 判 6/6）、Lab 03 相对 Lab 02 的 `changed_lines` 非空且准确。
3. **数值与探针精确回归**：
   - 固定种子对比 `POST /api/trace` 与 `lab02.py`/`lab03.py`/`solutions` 单批计算结果（`atol=1e-6`）；验证 Lab 02 缺 Fashion-MNIST 时返回 `422`（绝不合成）、Lab 03/V1 缺数据时返回 `data_mode="synthetic"`；
   - `lab01_autograd` 断言：`step 0` `w=0, b=0, loss≈18.0306, w_grad≈-9.4803, b_grad≈2.4`；`step 1` `w≈0.4740, b≈-0.12, loss1 < loss0`；`step 200` `loss < 0.02 * loss0`；`accumulate` 帧 `first_grad==3, without_clear==6, with_clear==3`；
   - `lab01_preprocess` 断言微样本像素匹配；`v1_live_perception` 断言两轨概率各和为 `1.0`；`v1_live_controller` 断言 7 帧动作序列与真实 `V1RuleController` 逐帧相等。
4. **绝不执行学习者代码哨兵测试**：
   - 在临时副本的 `labs/*.ipynb` 与 `src/**/*.py` 注入执行即抛出 `AssertionError("learner executed")` 的哨兵代码，依次调用 `/api/progress`、`/api/code?mode=learner`、`/api/trace`、`/api/probe`，断言全部正常成功且哨兵零触发。
5. **文案预算与禁词机检（防拥挤与去元注释护栏）**：
   - 机检 `course.py` 与前端静态文件：符号 `what ≤ 40` 字、步骤 `question ≤ 22` 字、`summary ≤ 50` 字、每条 `pitfall ≤ 60` 字；
   - 全局扫描后端 API 响应与 `src/viz/web/` 全部文件，断言不出现禁用词（`独立样例`、`学习者代码`、`参考实现运行中`、`悬停查看`、`残留占位行`），且前端零外链 CDN / 零 `innerHTML` 渲染源码。
6. **HTTP 安全与并发回归**：
   - 继承全部 V3 用例：非 `127.0.0.1` 绑定拒绝、Host/Origin 校验、无 CORS 头、重复 JSON 键、NaN/Infinity、未知字段、`bool` 冒充 `int`、超长请求体、路径穿越与符号链接逃逸、`/api/snippet` 返回 `404`、过期 `revision` 返回 `409`、并发请求不串数据、错误体脱敏无路径/堆栈。
   - 运行 `pytest tests/`，除简报注明的 `tests/test_smoke.py` 脚手架 TODO 检查外全绿。

### 7.2 可验证验收标准（机器 + 人工）

- [ ] **首屏即代码**：`960×720` 与 `960×540` 半屏下，首屏同时完整呈现顶栏、5 主站步骤条（含左右胶囊）、左栏参考代码与右栏检查器；整页纵向与横向滚动量均为 `0`。
- [ ] **1 次点击查清因果**：点代码内任意变量/函数，1 次点击在右栏看到用途、维度着色形状（及实测值）与可点击跳转的「从哪来 / 到哪去」；同名跨作用域变量（如 `train.loss` vs `eval.loss`）高亮与跳转绝不串线。
- [ ] **参考 / 我的代码诚实切换**：默认展示参考代码；切到「我的代码」正确对齐学习者实现（含 Lab 02 `x, y` 改名与 V1 TODO）且自动收起实时数值图，一键可切回参考。
- [ ] **Autograd 胶囊通关**：学习者不看外部解释，仅用 Lab 01 胶囊即可看懂「预测全 0」「loss 18.03」「w.grad −9.48」「更新后 0.474」「二次反传变 6」全部 5 个问题。
- [ ] **迁移与独立写作闭环**：在 Lab 03 开启变动对比可见改动集中在增强与模型；开启「默写」可在 VS Code 对照提纲与自查清单独立写出单轮训练与验证脚本（此项由学习者真人试用确认）。
- [ ] **视觉与工程底线**：深浅双主题在 `960×720` 与全屏下过审（视觉不拥挤、主次清晰、无 AI 元注释）；完全离线无外联；`labs/`、`solutions/`、学习者 `src/` 零改动；`pytest tests/test_viz.py` 全绿。

---

## §8 需学习者拍板的问题

以下 4 项涉及学习习惯与二期边界，均已给出推荐方案；若无异议，将直接按推荐项进入实现：

1. **首开默认落点：复习 Lab 02 还是直接跳到待做的 Lab 03？**
   - **推荐**：默认打开已完成的 **Lab 02**（真实 Fashion-MNIST 数据，先读通最干净的完整基线脚本），顶栏右侧固定「继续 Lab 03 · 图像变换 →」一键直达。
   - **备选**：每次打开直接落到当前进度下一步（Lab 03），更偏「每天续写作业」习惯（但本地暂无 CIFAR-10，首屏看到的会是模拟图片）。
2. **V1 阶段的代码展示：直读仓库真实 5 个文件，还是另写一份简化单文件脚本？**
   - **推荐**：**直读真实多文件**（默认打开 `scripts/train.py` 的 `run_training` 核心段，点击 `mods[...]` 跳进 `solutions/` 对应模块）。与你接下来要填的 4 个 `src/` 文件完全一致，不产生两套代码的维护漂移。
   - **备选**：把 V1 压成一份简化单脚本，阅读门槛更低，但与真实 `src/` 结构不一一对应。
3. **「我的代码」是否彻底取消后台自动运行（仅静态对照）？**
   - **推荐**：**彻底取消**。追踪与探针全部用参考实现稳定出图，切到「我的代码」时隐藏参考数值图并只看静态对照；你的代码继续用 Notebook 自测单元和终端验证。这样零元注释、零误导、零卡死风险。
   - **备选**：保留显式按钮手动运行你的代码（增加错误边界与维护复杂度）。
4. **默写练习：一期只做「遮挡提纲 + 自查清单」，还是同步做「运行从零脚本自动判题」？**
   - **推荐**：**一期先做遮挡提纲 + 自查清单**（你在 VS Code 空文件写完后自查），一期上线试用满意后，二期再评估是否加隔离运行 `practice/*.py` 的自动判题。
   - **备选**：一期即引入子进程沙箱判题（开发与安全测试周期更长）。

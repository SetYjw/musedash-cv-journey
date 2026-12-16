# 教学可视化平台 V3 · 审计整合与前后端唯一契约（spec.md）

> 审计与整合：Gemini（独立审计方）｜总负责人：Claude｜后端实现：GPT｜前端实现：Gemini｜视觉规范：Claude 另出。
> 上游最高优先级共识：`docs/viz-v3/brief.md`。本文件作为 V3 前后端并行开发与验收测试的**唯一技术契约**；具体视觉参数（色值、字号、间距、阴影）由 Claude 视觉规范定义，但所有前端渲染所需的数据字段均在本契约中固定。

---

## §00 总负责人裁决（用户已确认 · 优先级高于本文其他任何条款）

本节覆盖下文所有冲突内容。实现时凡与本节矛盾之处，一律以本节为准。

**R-1 · 扫描器修正（覆盖 §1-D4）**
- 修改 `src/viz/scanner.py`：同一语句块中位于 `return` / `raise` 之后的语句视为**不可达**，不参与「是否残留占位」判断。学习者当前的 `SimpleMLP.forward`、`train_one_epoch`、`evaluate` 因此判为 `completed`，Lab 02 = 6/6。
- 检测到不可达的 `raise NotImplementedError` 时，任务状态仍为 `completed`，但在进度响应中附 `residual_placeholders: [{"task_id", "file", "cell", "line"}]`；第 ⑤ 层高亮该行并显示一行轻提示「return 之后残留占位行，可删除」。
- 追踪模式据此对 Lab 02 全程使用**学习者实现**（`origins.*.source == "learner"`）。

**R-2 · 默认聚焦拆分为两个独立信号（覆盖 §1-D1、§5.3、§7.3 第 1 条中的定位规则；删除常量 `PREFER_LAB02_TRAIN_LOOP_FOCUS`）**
- `focus`（首屏默认打开位置，用于学习）：
  - 阶段 = 按 `lab02 → lab03 → v1` 顺序第一个含 `in_progress` 任务的阶段；若没有，则取**最后一个含 `completed` 任务的阶段**；若都没有，取 `lab02`。
  - 槽位 = 恒为该阶段的 `raw`（主轴起点），首屏自动加载默认样本，便于从头逐步追踪。
  - 当前工作树结果：`{"stage": "lab02", "slot": "raw"}`。
- `next_task`（「建议下一步」呼吸提示，用于推进作业）：按 `lab02 → lab03 → v1`、每阶段按主轴顺序，取第一个状态 ∈ {`in_progress`, `upcoming`} 的 slot；全部完成则为 `null`。当前工作树结果：`{"stage": "lab03", "slot": "transform"}`。
- 进度响应同时返回 `focus` 与 `next_task` 两个字段；前端首次加载定位到 `focus`，呼吸只作用于 `next_task`（若 `next_task` 在其他阶段，则阶段切换控件上对应阶段轻呼吸一次）。

**R-3 · 胶囊展开替换主轴（确认 §1-D2）**：展开胶囊时子轴替换吸顶主轴区域，顶部一行「← 回到训练主轴」。

**R-4 · 删除 V2 兼容层，重写测试（覆盖 §1-D3、§3.1 中 V2 路由、§8 文件名、§9.1 中「保留不动」与 `tests/test_viz_v3.py`）**
- **删除**：`src/viz/catalog.py`、`GET /api/state`、`GET /api/source`、`docs/superpowers/specs/2026-11-28-viz-v2-design.md`（已被本文取代）。
- `scanner.py` / `prober.py` 当前从 `catalog` 导入常量（`LAB01..03`、`DATASET`、`MODEL`、`TRAINER`、`TRANSFORMS`、`LIVE`）及 `get_catalog()` 的节点/阶段列表：把这些常量与 28 个任务 ID 表迁移到新模块（见下），`scanner.py` 改为从新任务表迭代；**28 个任务 ID 与 12 个 probe ID 原样保留**。
- **路由去掉 `v3` 前缀**（不再有 V2 共存）：`GET /api/course`、`GET /api/progress`、`POST /api/trace`、`GET /api/snippet`、`POST /api/probe`。下文所有 `/api/v3/xxx` 均按此改名理解。
- **模块去掉 `v3_` 前缀**：`src/viz/course.py`（原 `v3_catalog.py`，含任务表与路径常量）、`src/viz/progress.py`（原 `v3_progress.py`）、`src/viz/tracer.py`（原 `v3_tracer.py`）。
- **重写 `tests/test_viz.py`** 为 V3 套件：§8 全部检查 + 从旧测试迁移的扫描器、12 个探针、HTTP 安全边界用例（其中扫描器用例按 R-1 更新：新增「return 后不可达 raise 判 completed 且报 residual_placeholders」）。不新建 `tests/test_viz_v3.py`。
- 允许顺带修改 `scripts/viz_pipeline.py` 中已过时的终端提示「网页中按 / 打开速搜」（V3 无搜索）。
- 验收：`pytest tests/` 全绿（含 `tests/test_smoke.py`）。

---

## §0 审计结论

### 0.1 两份方案逐项对比与合并决策

| 维度 | Claude 方案优势 / 不足 | GPT 方案优势 / 不足 | 最终采纳与合并策略 |
| :--- | :--- | :--- | :--- |
| **信息架构** | 提出「骨架（10 slot）与内容（binding）分离」极清晰；Lab 01 保留 2 条子轴 6 节点（与 `scanner.py` 1:1）；但将 `evaluate` 支线改从 `forward` 分出（偏离 brief），且右胶囊多列括号节点。 | 严格按 brief 将 `eval` 从轮末分出；明确三阶段 `batches × epochs`（Lab02 `94×5`、Lab03 `125×6`、V1 `ceil(N/64)×30`）；右胶囊 4 节点与 brief 逐字对齐；但把 Lab 01 压扁为 2 节点，失去 autograd 闭环子轴结构。 | **合并**：采用 Claude 的「10 slot + 阶段 binding」模型与 Lab 01 双子轴 6 节点；采纳 GPT 的「`evaluate` 从轮末分出」、三阶段准确批次数/轮数、及右胶囊 4 节点（`截屏→ROI→推理→控制`）。 |
| **数据契约与 API 拆分** | 拆分静态课程与动态进度（刷新轻）；首创 `dims: [[size, role]]` 维度色契约与结构化 6 层对象（`L6_tips: {pitfall, cpp}`）；**但误以为 `/api/source` 可读 `labs/` 且带 `symbol` 参数**，并删掉 V2 `/api/state`。 | 使用 `/api/v3/*` 命名空间完全保留 V2 兼容；设计 `GET /api/v3/snippet?ref=` 解决 notebook 只读代码片段且不放开 `labs/`；引入 `revision` 指纹 + `409` 防脏读；错误码与安全校验极其严密；**但把静态课程与进度打包进同一 `state` 且未拆分 `pitfall`/`cpp`**。 | **合并**：采用 `/api/v3/*` 保留 V2 兼容；拆分 `GET /api/v3/course` + `GET /api/v3/progress`（均带 `revision`）；采纳 GPT 的 `GET /api/v3/snippet?ref=`、错误码表与严格 JSON 校验；采纳 Claude 的 `dims: [[size, role]]`、结构化 6 层与 `L6_tips: {pitfall, cpp}`；采纳 GPT「仅 B/C/H/W/K 用彩色，`D/F` 用中性色」。 |
| **张量与图像编码** | 提议传数值矩阵让前端 Canvas 自绘（支持悬停像素值与统一色标）；但只传 7 张陪跑缩略图，且大张量 RGB 细节未给全。 | `batch.sheet` 传 8×8 真实拼图 PNG（单图含 64 张真实样本，前端可直接裁剪画叠放卡片或网格），`eval` 返回真实独立验证批首图与指标；但 `raw` 仅传 PNG 未明说像素悬停方案，且 V1 传 `64×64×3` `unit`/`normalized` 全值会让单次响应膨胀 ~180 KiB。 | **合并**：Lab 02 单通道 28×28 同时传轻量 `data_url` PNG + 784 数值矩阵（仅 ~5 KiB）；RGB 阶段（Lab 03 / V1）传无损 PNG `data_url` + 通道统计 + 标准化参数（前端经 Canvas `getImageData` 精确读像素并换算），避免 JSON 膨胀；**采纳 GPT 的 `batch.sheet` 8×8 PNG 与真实 `eval` 独立验证批**。 |
| **追踪计算流程** | 流程简明，副本模型保证重复请求一致；**但 `forward`/`logits` 用 `model.eval()` 而 `backward`/`step` 用 `model.train()`，导致同一次轨迹内 `logits` 与 `loss` 数学上不一致**；且直接复用 `prober._fashion_samples()` 不可行。 | **单次 `model.train()` 步进 + hook 全程截获**，保证 `flat`/`hidden`/`logits`/`loss`/`grad`/`step` 严格自洽；**保存恢复 CPU RNG + BN buffers 同掩码复算 `loss_after`**，使 `decrease` 真正可比；区分 `seed / seed+1 / seed+2` 独立随机流；但独立常驻子进程在 Windows 上引入冷启动、内存与退出清理复杂度。 | **采纳 GPT 的单步 hook 自洽计算与同掩码复算**，去掉独立子进程改为进程内统一 `_COMPUTE_LOCK` 串行执行（见 §0.3 实测与权衡）；新增独立缓存的 IDX 原始读取器（不直接调用 `prober._fashion_samples()`）。 |
| **降级逻辑与缺数据策略** | 提出 slot 级独立降级思路；**但 Lab 02 缺数据时降级为合成图（违背 brief）**；且对当前工作树学习者代码的失败原因描述与实际不符。 | 坚持「Lab 02 永不合成，缺损返回 422」，Lab 03/V1 缺数据时用确定性合成图库走真实变换与模型；按组件挑选学习者/参考实现，执行失败时从同一初态完整重跑，绝不拼接半成品结果。 | **完全采纳 GPT 的降级与隔离原则**：Lab 02 缺损返 422；Lab 03/V1 合成数据带 `data_mode: "synthetic"`；失败后从同一初态按组件降级重跑；`origins` 精确记录每槽来源与脱敏原因码。 |
| **进度映射与默认焦点** | 复用 `scanner.py` 不改，映射清晰；R1 提出规则化定位到首个未完成 slot（当前落 `forward`），并坦诚标注与 brief 差异；但将 Lab 03 `dataset` 误映射到 `cifar_transforms`。 | 精确校验 `scanner.py` 28 任务 ID，明确按阶段去重后的非 `ready` 任务计分母（Lab 02 `3/6`、Lab 03 `0/4`、V1 `0/6`）；对 Lab 02 加特判使其落在 `backward`（`train_loop`）。 | **合并**：采纳 GPT 的精确任务映射与去重计数规则；将 Lab 03 复用槽归入 `status: "ready"` + `reuse_note`（不增第 5 种状态）；默认定位规则提交用户裁决（§1-D1），契约同时写明两种规则的可配置实现点。 |
| **测试与安全** | 提出**文案字数上限的自动化单测**（把防拥挤硬约束机器化），非常关键；但主张重写 `tests/test_viz.py` 且未覆盖 Origin、重复键、bool-as-int 等安全边界。 | 安全边界测试最完整（Host、Origin、无 CORS、重复键、Transfer-Encoding、编码穿越、联接逃逸）；数值测试用独立 PyTorch 对照 `atol=1e-6`；主张保留 V2 兼容不破坏现有 `tests/test_viz.py`。 | **合并**：保留 V2 兼容使 `tests/test_viz.py` 全绿不改；新建 `tests/test_viz_v3.py`（见 §1-D3 裁决）融合 Claude 的文案预算断言 + GPT 的数值精确对照、降级隔离与全套安全边界测试。 |

---

### 0.2 经代码核实发现的事实错误与设计缺陷

以下每条均在 `E:/AI-Worktrees/musedash-cv-journey/viz-v3` 实测/核对源码确认：

1. **[Claude 方案 · 致命契约冲突] `/api/source` 不支持 `labs/` 目录且不支持 `symbol` 参数**
   - 方案原文：`proposal-claude.md:70, 116` 声明 `GET /api/source?file=&symbol=`「保留现有白名单」，同时 `L5_code.file` 指向 `labs/02_mlp_mnist_pipeline.ipynb`。
   - 代码证据：`src/viz/server.py:23` 定义 `_SOURCE_DIRECTORIES = {"src", "solutions", "scripts", "configs", "docs"}`，明确不包含 `labs`；`src/viz/server.py:114-153` 仅接受单一 `file` 参数且返回整文件；`tests/test_viz.py:654` 断言 `file=labs/01_tensor_and_autograd.ipynb` 必须返回 `400/403`。且 `labs/02_mlp_mnist_pipeline.ipynb` 含 53 KB 含 base64 图表输出，不宜整文件开放。
   - 修正：采纳 GPT 的 `GET /api/v3/snippet?ref=`，基于白名单注册表仅返回剥离输出/元数据的代码片段。

2. **[Claude 方案 · 事实误差] 学习者 `SimpleMLP.forward`、`train_one_epoch`、`evaluate` 并不会抛出 `NotImplementedError`**
   - 方案原文：`proposal-claude.md:159` 示例写 `"你的 SimpleMLP 尚未完成（forward 抛出 NotImplementedError）"`。
   - 代码证据：`labs/02_mlp_mnist_pipeline.ipynb:149-150`（`SimpleMLP.forward`）、`:236-238`（`train_one_epoch`）、`:266-270`（`evaluate`）中，学习者**已写完实现并 `return`**（且已跑通自测，`val_acc=0.849`），仅漏删了 `return` 之后的**不可达** `raise NotImplementedError(...)`。实跑 `scan_progress` 结果为：`fashion_dataset=completed`, `dataloader_batch=completed`, `simple_mlp=in_progress`, `cross_entropy=completed`, `train_loop=upcoming`, `eval_loop=upcoming`（3/6）。
   - 修正：降级原因码必须区分「扫描未完成（含残留占位 `raise`）」（`incomplete` / `todo`）与「运行时抛出异常」（`runtime_error`），并在第 ⑤ 层源码高亮残留 `raise` 行号。

3. **[Claude 方案 · 数值自洽缺陷] `eval()` 录 `logits` + `train()` 算 `loss/backward`**
   - 方案原文：`proposal-claude.md:189` 要求「`model.eval()` 下取 forward/logits，训练步骤用 `model.train()`」。
   - 代码证据：`SimpleMLP` 含 `nn.Dropout(0.2)`（`solutions/labs/02_mlp_mnist_pipeline_solution.ipynb:121`），`SimpleMuseDashCNN` 含 `BatchNorm2d` + `Dropout(0.25)`（`solutions/models/simple_cnn.py:18, 51`）。两种模式下前向输出不同，会导致界面上 `logits` 柱子算出的交叉熵与 `loss` 槽展示的数值对不上。
   - 修正：采纳 GPT 方案，整个训练轨迹（`forward`→`logits`→`loss`→`backward`→`step`）均来自**同一次 `model.train()` 步进**，经 hook 截获；`loss_after` 恢复相同 CPU RNG 与 buffers 复算。

4. **[Claude 方案 · 复用接口事实误差] 不能直接复用 `prober._fashion_samples()`**
   - 方案原文：`proposal-claude.md:185` 要求「复用 `prober._fashion_samples()` 直接读 idx 文件」。
   - 代码证据：`src/viz/prober.py:256-290` 的 `_fashion_samples()` 默认 `limit=64`，直接返回归一化到 `[-1, 1]` 的 `float32`（丢失原始 `uint8` 像素与 `[0, 1]` 中间态），且文件缺损时**静默回退合成图**。
   - 修正：仅复用 `prober._idx_file` 的文件打开逻辑，在 `v3_tracer.py` 中实现带严格校验与进程缓存的原始 uint8 IDX 读取器（6000 训练 + 1000 验证）。

5. **[Claude 方案 · 教学准确性缺陷] 将第一层权重梯度热力图解释为「神经元看这张图哪里」**
   - 方案原文：`proposal-claude.md:179` 拟在第 ⑥ 层解释「这是第 37 号隐藏神经元看这张图哪里」。
   - 事实核实：`weight.grad` 是**整批 64 张图的平均损失**对权重的偏导（$\partial \mathcal{L}_{\text{batch}} / \partial W_1$），而非单张图的显著性图（saliency map）。
   - 修正：按 GPT §6 纠正口径，明确标注「整批 64 张样本损失对首层第 $k$ 个隐藏单元输入权重的梯度」（CNN 为首卷积核 `[0, 0]` 的 $3 \times 3$ 梯度）。

6. **[Claude 方案 · 内部不一致] `L3_view.kind` 与前端 `views/` 模块清单不匹配**
   - 方案原文：`proposal-claude.md:114` 列出 10 种 `kind`（含 `heatmap`、`split`），`proposal-claude.md:207-215` 仅列 8 个文件，缺失 `heatmap` 与 `split`。
   - 修正：本契约 §3.2 与 §7.1 严格固定 12 种 `L3_view.kind`（主轴 11 种 + 胶囊 `probe_view` 1 种），由 `src/viz/web/js/views/` 下 11 个渲染模块（其中 `image_raw` 与 `dataset_sample` 共用 `image_raw.js`）+ `index.js` 注册表完整承接，并由单测强校验。

7. **[Claude 方案 · 进度映射小误] Lab 03 `dataset` 映射到 `cifar_transforms`**
   - 代码证据：`src/viz/scanner.py:314-319` 中 `cifar_transforms` 仅扫描 `train_tf`/`eval_tf`，不检查 `train_full`/`val_full`；`labs/03_cnn_cifar10_visual.ipynb:44-45` 数据集行本身无 TODO。
   - 修正：Lab 03 仅 `transform` 映射 `cifar_transforms`（`ready`），`dataset` 为仓库提供（`progress_ids: []`）。

8. **[GPT 方案 · 胶囊信息架构不足] Lab 01 压缩为 2 个节点，丢失 Autograd 闭环子轴**
   - 方案原文：`proposal-gpt.md:24, 65` 仅设 `pre.layout`、`pre.autograd` 两个节点。
   - 共识核实：`brief.md:23` 明确要求「子轴：张量布局 / autograd 闭环」。把前向、MSE、反传、SGD 更新揉进单个节点，无法直观映射主轴闭环。
   - 修正：采纳 Claude 的 Lab 01 双子轴 6 节点（2 + 4）。

9. **[GPT 方案 · 有效载荷与结构缺口] RGB 阶段传全量浮点数组偏重、缺少 `L6` 避坑/C++ 分栏与机检字数预算**
   - 计算核实：V1 图像为 `(3, 64, 64)` = 12,288 浮点；`unit` + `normalized` 两个全值 JSON 数组仅数值文本就约 180 KiB；且 `raw` 仅传 PNG 未明确前端像素悬停读法；`tips: s[]` 未分离 `brief.md:37` 要求的「避坑提示 / C++ 类比」。
   - 修正：灰度 28×28 传 PNG + 784 数值矩阵（~5 KiB）；RGB 阶段传无损 PNG + 通道统计 + 标准化参数，前端由 Canvas `getImageData` 精确支持像素悬停（响应总大小稳定在 50–110 KiB）；`L6_tips` 固定拆为 `{pitfall, cpp}` 并加入单测字数校验。

### 0.3 实测基准数据（验证性能预算与架构选择）

在 `E:/AI-Worktrees/musedash-cv-journey/viz-v3` 使用 `E:/musedash-cv-journey/.venv/Scripts/python.exe`（PyTorch `2.6.0+cu124`、torchvision `0.21.0+cu124`、CPU 单线程 `torch.set_num_threads(1)`）实测结果：

| 操作 | 实测耗时（CPU 单线程） | 结论 |
| :--- | :---: | :--- |
| 读取本地 Fashion-MNIST 裸 IDX（6000 训练 + 1000 验证） | **12.91 ms** | 进程内缓存后热请求 ≈ 0 ms |
| Lab 02 `SimpleMLP` 单步训练（bs=64）+ 同批复算 + 验证批（bs=64） | 冷 **62.86 ms** / 热 **8.5–9.2 ms** | 远低于 500 ms 目标 |
| Lab 03 `MiniCIFARCNN` 单步训练（bs=64）+ 验证批（bs=64） | **285.84 ms** | 远低于 2000 ms 目标 |
| V1 `SimpleMuseDashCNN`（base_channels=32）单步训练（bs=64）+ 验证批（bs=64） | **1336.50 ms**（bs=16 为 314.81 ms） | 符合 bs=64 配置且在 2000 ms 内 |

**关于 GPT「独立常驻计算子进程」建议的权衡决策**：不采纳子进程方案，采用**进程内统一 `_COMPUTE_LOCK` 串行执行**。理由：(1) Windows `spawn` 模式下独立进程需二次加载 PyTorch（+1.5–2 s 启动延迟、+300 MB 内存），且 `start_viz.bat` Ctrl+C 或 `pytest` 关闭时易产生孤儿进程；(2) `v3_tracer` 仅向 `train_one_epoch`/`evaluate` 传入**单批 DataLoader（长度 1）**且不执行 notebook 顶层训练循环，正常学习者代码热耗时仅 ~9 ms；(3) 符合 `brief.md` 零构建、轻量标准库定位。

---

## §1 与 brief 共识的偏差清单

| 编号 | 来源 | 偏离 `brief.md` 的内容 | 审计方建议 | 裁决类别 |
| :---: | :--- | :--- | :--- | :---: |
| **D1** | Claude R1 | `brief.md:64` 验收标准写「首屏默认展开节点自动定位到学习者当前卡住的 `train_loop`」。但 `scan_progress` 实扫当前工作树时，`simple_mlp`（`forward`）为 `in_progress`（`return` 后残留不可达 `raise`），排在 `train_loop`（`backward`）之前。Claude 提议规则化为「按主轴顺序选首个未完成 slot」（当前会落在 `forward`）；GPT 提议对 Lab 02 加特判「批次已完成且 `train_loop` 未完成时优先 `backward`」。 | 建议采纳通用规则「首个未完成 slot」（不写死特判），或在验收前由学习者清理 `SimpleMLP.forward` 残留占位行；若希望当前快照下严格先落在 `backward`，则启用 GPT 的 Lab 02 优先规则。契约 §5.3 先写明两分支开关，待用户定夺。 | **需用户裁决** |
| **D2** | Claude R2 | `brief.md:23, 28` 定义左右两个「可折叠胶囊」，未明确展开时是否替换主轴。Claude 提议展开胶囊时用子轴**替换**吸顶主轴区域（主轴折成一行「← 回到训练主轴」面包屑），而非主轴+子轴双排并列。 | 建议采纳「展开替换主轴 + 一键返回面包屑」：960px 半屏下双排吸顶会严重挤压第 ③ 层视觉焦点高度，替换式更符合「首屏三块、同屏单焦点」。 | **需用户裁决** |
| **D3** | Claude §5 / GPT §6-1 | `brief.md:16` 要求「只重做 `src/viz/`」，`brief.md:68` 要求「`pytest tests/` 全绿」。但现有 `tests/test_viz.py` 强锁 V2 的 28 节点与 `/api/state`。Claude 主张重写 `tests/test_viz.py`；GPT 主张保持 V2 兼容不改 `tests/test_viz.py`，并建议另行批准在 `tests/` 持久化 V3 测试。 | 建议**后端保留 V2 兼容层**（现有 `tests/test_viz.py` 零改动全绿）+ **批准新增 `tests/test_viz_v3.py`** 覆盖全部 V3 契约、数值、文案预算与安全测试。 | **需用户裁决** |
| **D4** | 两方案共识 | `labs/02_mlp_mnist_pipeline.ipynb` 中学习者已写出 `SimpleMLP.forward`/`train_one_epoch`/`evaluate` 的 `return`，仅留不可达 `raise NotImplementedError`。按 `scanner.py` 原口径报 3/6 并在追踪中标「参考实现运行中」。 | 保持 `scanner.py` 口径不变（与 brief 3/6 及旧测试一致），在第 ⑤ 层源码区标出残留占位行号并提示删除即可切换为自己的实现。 | 技术细节可定 |
| **D5** | Claude §1.1 | `brief.md:22` 写「验证 = 主轴末端分出的灰色支线」。Claude 将分叉起点改为 `forward` 槽。 | 回归 brief：验证支线从主轴末端（`step` 之后）分出，避免让初学者误以为验证用同一训练批；详情内明示复用前向逻辑、无反传更新。 | 技术细节可定 |
| **D6** | GPT §1 | `brief.md:23` 要求左胶囊含「张量布局 / autograd 闭环」子轴。GPT 将 Lab 01 压为 2 节点，丢失 autograd 闭环 4 步结构。 | 回归 brief：采纳 Claude 的 Lab 01 双子轴 6 节点（2 + 4），与 `scanner.py` 一一对应。 | 技术细节可定 |
| **D7** | Claude §3-1 | `brief.md:43` 要求「Lab 02 全程真实数据；Lab 03 / V1 在数据下载前用合成张量」。Claude 对 Lab 02 缺数据静默回退合成图。 | 回归 brief：采纳 GPT 方案，Lab 02 缺损本地 IDX 返回 422 及修复指引，永不合成；仅 Lab 03 / V1 支持合成示意。 | 技术细节可定 |
| **D8** | Claude §2.2 | `brief.md:47` 要求彩色只给 B/C/H/W/类别 5 种维度语义。Claude 在 `dim_roles` 中并列 `feature (D)` 未标中性。 | 回归 brief：`dim_roles` 增加 `semantic_color: boolean`，仅 B/C/H/W/K 为 `true`，D/F 与标量为 `false`（中性灰）。 | 技术细节可定 |
| **D9** | Claude R3 | 追踪模式仅运行随机初始化模型的单步更新，不提供预训练后对比。 | 本期坚持随机初始化单步追踪（零等待、完全可复现、强化 `loss ≈ ln(K)` 教学点），训练后对比留作后续版本。 | 技术细节可定 |

---

## §2 信息架构

### 2.1 全局维度语义（`dim_roles`）

全站所有形状文字、标尺、图例均按此表 `role` 字段渲染，禁止前端自行猜测：

| `role` | `symbol` | `label` | `semantic_color` | 说明 |
| :--- | :---: | :--- | :---: | :--- |
| `batch` | `B` | 批次 | `true` | 批大小（同批样本数） |
| `channel` | `C` | 通道 | `true` | 颜色通道或卷积特征通道 |
| `height` | `H` | 高 | `true` | 空间高度（行数） |
| `width` | `W` | 宽 | `true` | 空间宽度（列数） |
| `class` | `K` | 类别 | `true` | 分类类别数（10 或 4） |
| `feature` | `D` | 特征 | `false` | 展平或隐藏层向量长度，一律中性灰 |
| `scalar` | `()` | 标量 | `false` | 0 维标量（如 loss），一律中性灰 |

### 2.2 通用训练主轴槽位（全阶段固定 10 个）

节点 ID 统一规则：`f"{stage_id}.{slot_id}"`（如 `lab02.backward`）。主轴上每个节点只显示**图标 + `short` 短名（≤ 4 汉字）+ 状态点**，禁止出现任何解释文字。

| 顺序 | `slot_id` | `short` | `icon` | `zone` | 说明（仅用于文档与无障碍 `aria-label`，不画在主轴上） |
| :---: | :--- | :---: | :--- | :---: | :--- |
| 1 | `raw` | 原图 | `image-file` | `prep` | 循环外：磁盘上的原始图像文件或像素数组 |
| 2 | `dataset` | 数据集 | `database` | `prep` | 循环外：`__len__` + `__getitem__`，按索引取单样本 |
| 3 | `transform` | 预处理 | `sliders` | `prep` | 循环外配置、取样时执行：转张量、增强与标准化 |
| 4 | `batch` | 批次 | `layers` | `loop` | 批内：`DataLoader` 把 `B` 张单样本堆叠成批次 |
| 5 | `forward` | 前向 | `cpu` | `loop` | 批内：模型提取特征（MLP 展平+隐藏层 / CNN 多级卷积+池化） |
| 6 | `logits` | 得分 | `bar-chart` | `loop` | 批内：每个样本 `K` 个类别的未归一化原始得分 `logits` |
| 7 | `loss` | 损失 | `target` | `loop` | 批内：`CrossEntropyLoss(logits, labels)` 归约为标量损失 |
| 8 | `backward` | 反传 | `rotate-ccw` | `loop` | 批内：`optimizer.zero_grad()` 清零 → `loss.backward()` 写入 `.grad` |
| 9 | `step` | 更新 | `arrow-up-circle` | `loop` | 批内：`optimizer.step()` 按梯度原地更新参数 |
| 10 | `evaluate` | 验证 | `check-circle` | `eval` | 轮末灰色支线：独立 `val_loader`，`model.eval()` + `torch.inference_mode()`，无反传与更新 |

**拓扑连接（`topology`）**：
- 主链顺序：`raw → dataset → transform → batch → forward → logits → loss → backward → step`（其中 `prep` 与 `loop` 之间以视觉分隔线/虚线区分「循环外只配置一次」与「循环内逐批执行」）。
- 批回环弧（画在主轴下方）：`from: "step"`, `to: "batch"`，下方标注阶段 `loop_label`（如 `× 每轮 94 个 batch / × 5 个 epoch`）。
- 验证灰支线（画在主轴末端下方）：`from: "step"`, `to: "evaluate"`，支线标注 `model.eval() + inference_mode()`。

### 2.3 三阶段元数据与 Binding 总表

| 阶段 `id` | `label` | `classes`（按类别 ID 0..K-1） | `batch_size` | `batches` | `last_batch_size` | `epochs` | `loop_label` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `lab02` | Lab 02 · MLP | `["T 恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]` | 64 | 94 | 48 | 5 | `× 每轮 94 个 batch / × 5 个 epoch` |
| `lab03` | Lab 03 · CNN | `["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]` | 64 | 125 | 64 | 6 | `× 每轮 125 个 batch / × 6 个 epoch` |
| `v1` | V1 · 实机训练 | `["empty", "hit", "gear", "hold"]` | 64 | `ceil(N/64)` 或 `null` | 动态或 `null` | 30 | 有数据时填 `N`，无数据时 `× 每轮 N 个 batch / × 30 个 epoch` |

**三阶段 30 个 Binding 完整映射表**（`progress_ids` 均来自 `scanner.py` 原任务 ID；空数组表示仓库提供 `ready`）：

| `slot_id` | `L3_view.kind`（Lab02 / Lab03 / V1） | Lab 02（代码符号 / `progress_ids` / `snippet_ref`） | Lab 03（代码符号 / `progress_ids` / `snippet_ref`） | V1 训练（代码符号 / `progress_ids` / `snippet_ref`） |
| :--- | :--- | :--- | :--- | :--- |
| `raw` | `image_raw` | `FashionMNIST/raw` / `[]` / `lab02.setup` | `CIFAR10` / `[]` / `lab03.setup` | `data/dataset/train` / `[]` / `v1.dataset_scan` |
| `dataset` | `dataset_sample` | `train_ds, val_ds` / `["fashion_dataset"]` / `lab02.setup` | `train_full, Subset` / `[]` / `lab03.setup` | `MuseDashWindowDataset` / `["musedash_dataset"]` / `v1.dataset_cls` |
| `transform` | `transform_compare` | `tf (ToTensor+Normalize)` / `[]` / `lab02.setup` | `train_tf, eval_tf` / `["cifar_transforms"]` / `lab03.setup` | `build_train/eval_transform` / `["v1_transforms"]` / `v1.transforms` |
| `batch` | `batch_stack` | `train_loader, val_loader` / `["dataloader_batch"]` / `lab02.loader` | `train_loader, val_loader` / `[]` / `lab03.setup` | `scripts/train.py train_loader` / `[]` / `v1.train_loader` |
| `forward` | `flatten_mlp` / `fmap_strip` / `fmap_strip` | `SimpleMLP` / `["simple_mlp"]` / `lab02.mlp` | `MiniCIFARCNN.stage1/2/3/pool` / `["conv_stage1","conv_stage2_3","adaptive_avg_pool"]` / `lab03.cnn` | `SimpleMuseDashCNN.features/pool` / `["simple_musedash_cnn"]` / `v1.cnn` |
| `logits` | `logits_bars` | `SimpleMLP.net[4]` / `["simple_mlp"]` / `lab02.mlp` | `MiniCIFARCNN.head` / `["linear_head"]` / `lab03.cnn` | `SimpleMuseDashCNN.classifier` / `["simple_musedash_cnn"]` / `v1.cnn` |
| `loss` | `loss_scalar` | `nn.CrossEntropyLoss` / `["cross_entropy"]` / `lab02.train_call` | `criterion`（复用 Lab02）/ `[]` / `lab03.loop` | `compute_class_weights + CE` / `["class_weights"]` / `v1.class_weights` |
| `backward` | `grad_panel` | `train_one_epoch (zero_grad+backward)` / `["train_loop"]` / `lab02.train_fn` | 复用 Lab02 循环 / `[]` / `lab03.loop` | `train_one_epoch (AMP+clip)` / `["trainer_amp_loop"]` / `v1.train_fn` |
| `step` | `param_delta` | `AdamW + optimizer.step` / `["train_loop"]` / `lab02.train_fn` | `AdamW(wd=1e-4)` 复用 / `[]` / `lab03.loop` | `AdamW + scaler/opt.step` / `["trainer_amp_loop"]` / `v1.train_fn` |
| `evaluate` | `eval_branch` | `evaluate` / `["eval_loop"]` / `lab02.eval_fn` | 复用 Lab02 验证 / `[]` / `lab03.loop` | `evaluate_one_epoch` / `["checkpoint_eval"]` / `v1.eval_fn` |

> 注：Lab 03 的 `loss`、`backward`、`step`、`evaluate` 四个槽均设非空 `reuse_note: "本阶段训练与验证循环由仓库提供，核心五步与 Lab 02 完全一致。"`，前端在 `status == "ready"` 灰点基础上显示「复用 Lab 02」标签。

### 2.4 两个可折叠胶囊（子轴）

胶囊节点同样采用固定 6 层详情，第 ③ 层统一使用 `L3_view.kind = "probe_view"`，通过 `POST /api/probe` 渲染并显式标注「独立样例」。

1. **左胶囊** `id: "pre"`, `side: "left"`, `label: "前置原理 · Lab 01"`（包含 2 条独立子轴）：
   - **子轴 A** `id: "pre_layout"`, `title: "张量布局"`, `loop: null`：
     - `pre.raw_nhwc`（短名 `原像素` / `progress_ids: ["raw_nhwc_tensor"]` / `probe_id: "lab01_preprocess"` / `snippet_ref: "lab01.preprocess"`）
     - `pre.preprocess`（短名 `转布局` / `progress_ids: ["preprocess_batch"]` / `probe_id: "lab01_preprocess"` / `snippet_ref: "lab01.preprocess"`）
   - **子轴 B** `id: "pre_autograd"`, `title: "Autograd 闭环"`, `loop: {"from": "pre.sgd_step", "to": "pre.linear_forward", "label": "× 200 步梯度下降"}`：
     - `pre.linear_forward`（短名 `线性前向` / `progress_ids: ["linear_forward"]` / `probe_id: "lab01_autograd"` / `snippet_ref: "lab01.manual_sgd"`）
     - `pre.mse_loss`（短名 `均方误差` / `progress_ids: ["mse_loss"]` / `probe_id: "lab01_autograd"` / `snippet_ref: "lab01.manual_sgd"`）
     - `pre.autograd_backward`（短名 `反向求导` / `progress_ids: ["autograd_backward"]` / `probe_id: "lab01_autograd"` / `snippet_ref: "lab01.manual_sgd"`）
     - `pre.sgd_step`（短名 `参数更新` / `progress_ids: ["sgd_step"]` / `probe_id: "lab01_autograd"` / `snippet_ref: "lab01.optim_sgd"`）

2. **右胶囊** `id: "live"`, `side: "right"`, `label: "训练之后 · 实机推理"`（1 条逐帧循环子轴，全部 `ready` 灰点，不实际截屏或发键）：
   - **子轴** `id: "live_loop"`, `title: "逐帧推理与控制"`, `loop: {"from": "live.control", "to": "live.capture", "label": "× 60 FPS 逐帧循环"}`：
     - `live.capture`（短名 `截屏` / `progress_ids: ["window_capture"]` / `probe_id: "v1_live_perception"` / `snippet_ref: "live.capture"`）
     - `live.roi`（短名 `ROI` / `progress_ids: ["roi_crop"]` / `probe_id: "v1_live_perception"` / `snippet_ref: "live.roi"`）
     - `live.predict`（短名 `推理` / `progress_ids: ["window_perception"]` / `probe_id: "v1_live_perception"` / `snippet_ref: "live.predict"`）
     - `live.control`（短名 `控制` / `progress_ids: ["v1_rule_controller", "input_driver"]` / `probe_id: "v1_live_controller"` / `snippet_ref: "live.control"`）

> 覆盖核对：Lab 01（6）+ Lab 02（6）+ Lab 03（5）+ V1（6）+ Live（5）= **28 / 28**，与 `scanner.py` 全部任务 ID 100% 闭环无遗漏。

---

## §3 后端 API 完整契约

### 3.1 路由总览与安全边界

| 方法 | 路径 | 归属 | 频率 | 用途 |
| :--- | :--- | :---: | :--- | :--- |
| `GET` | `/`、`/styles.css`、`/app.js` 及显式白名单 `/css/*.css`、`/js/**/*.js` | 静态 | 首次加载 | V3 前端静态资源（严禁目录通配） |
| `GET` | `/api/v3/course` | V3 | 页面加载 1 次 | 固定骨架、维度角色、三阶段与两胶囊的全部 6 层教学文案 |
| `GET` | `/api/v3/progress` | V3 | 加载 / 点同步 / 窗口聚焦 | 实时 AST 扫描结果、阶段进度、`revision`、数据可用性、推荐焦点 |
| `POST` | `/api/v3/trace` | V3 | 选阶段或选样本时 | 一次返回该阶段全部 10 个槽位的样本追踪轨迹 |
| `GET` | `/api/v3/snippet?ref=<id>[&revision=<rev>]` | V3 | 展开第 ⑤ 层时 | 按注册表安全读取代码片段（`.ipynb` 仅代码不含输出 / `.py` 符号区间） |
| `POST` | `/api/probe` | V2/V3 复用 | 打开胶囊节点第 ③ 层时 | 原 12 个 CPU 探针（契约完全不变） |
| `GET` | `/api/state` | V2 兼容 | 仅旧测试 | 严格保留 V2 响应（V3 前端不调用） |
| `GET` | `/api/source?file=...` | V2 兼容 | 仅旧测试 | 严格保留 V2 响应与白名单（不开放 `labs/`） |

**统一安全与错误边界（V3 路由强制执行）**：
1. 服务仅允许绑定 `127.0.0.1`；必须存在且仅存在一个 `Host` 请求头，小写精确匹配 `127.0.0.1:<port>` 或 `localhost:<port>`（否则 `403 forbidden_host`）。
2. 若请求携带 `Origin` 头，必须精确匹配 `http://127.0.0.1:<port>` 或 `http://localhost:<port>`（否则 `403 forbidden_origin`）；不返回任何 `Access-Control-Allow-*` 响应头。
3. 所有响应携带 `Cache-Control: no-store` 与 `X-Content-Type-Options: nosniff`；JSON 序列化强制 `allow_nan=False`。
4. `POST` 仅接受 `Content-Type: application/json`（否则 `415`）；拒绝 `Transfer-Encoding`、缺失/多个/非正整数 `Content-Length`（`400`）；请求体上限 `16384` 字节（超限 `413`）；UTF-8 严格解码；JSON 解析使用 `object_pairs_hook` 拒绝重复键（`400 duplicate_key`）；拒绝非对象根、未知字段、及以 `bool` 冒充 `int`（`type(v) is int` 校验）。
5. 统一错误响应结构：`{"error": "<面向学习者的中文提示>", "code": "<machine_code>"}`（`409` 额外附 `"current_revision": "<rev>"`）。**V3 接口严禁回显绝对磁盘路径、Python Traceback 或原始异常栈**。
6. 状态码语义：`400`（参数/JSON 非法）、`403`（Host/Origin/路径越界）、`404`（路由或 ref 不存在）、`409`（`revision` 过期）、`413`（请求体超限）、`415`（非 JSON）、`422`（数据缺失/损坏或追踪不可计算）、`500`（内部故障）、`503`（计算锁超时繁忙）。

---

### 3.2 `GET /api/v3/course`

返回纯静态教学骨架与 6 层文案（启动后不变；不包含动态进度，不依赖数据是否下载）。

**响应 JSON Schema 与示例**：

```jsonc
{
  "schema_version": 3,
  "dim_roles": {
    "batch":   { "symbol": "B",  "label": "批次", "semantic_color": true },
    "channel": { "symbol": "C",  "label": "通道", "semantic_color": true },
    "height":  { "symbol": "H",  "label": "高",   "semantic_color": true },
    "width":   { "symbol": "W",  "label": "宽",   "semantic_color": true },
    "class":   { "symbol": "K",  "label": "类别", "semantic_color": true },
    "feature": { "symbol": "D",  "label": "特征", "semantic_color": false },
    "scalar":  { "symbol": "()", "label": "标量", "semantic_color": false }
  },
  "slots": [
    { "id": "raw",       "short": "原图",   "icon": "image-file",      "zone": "prep" },
    { "id": "dataset",   "short": "数据集", "icon": "database",        "zone": "prep" },
    { "id": "transform", "short": "预处理", "icon": "sliders",         "zone": "prep" },
    { "id": "batch",     "short": "批次",   "icon": "layers",          "zone": "loop" },
    { "id": "forward",   "short": "前向",   "icon": "cpu",             "zone": "loop" },
    { "id": "logits",    "short": "得分",   "icon": "bar-chart",       "zone": "loop" },
    { "id": "loss",      "short": "损失",   "icon": "target",          "zone": "loop" },
    { "id": "backward",  "short": "反传",   "icon": "rotate-ccw",      "zone": "loop" },
    { "id": "step",      "short": "更新",   "icon": "arrow-up-circle", "zone": "loop" },
    { "id": "evaluate",  "short": "验证",   "icon": "check-circle",    "zone": "eval" }
  ],
  "topology": {
    "main_order": ["raw", "dataset", "transform", "batch", "forward", "logits", "loss", "backward", "step"],
    "loop": { "from": "step", "to": "batch" },
    "eval_branch": {
      "from": "step",
      "to": "evaluate",
      "badge": "model.eval() + inference_mode()"
    }
  },
  "stages": [
    {
      "id": "lab02",
      "label": "Lab 02 · MLP",
      "short_label": "Lab 02",
      "subtitle": "Fashion-MNIST 28×28 灰度 10 分类",
      "classes": ["T 恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"],
      "classes_en": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
      "default_seed": 42,
      "batch_size": 64,
      "epochs": 5,
      "expected_batches": 94,
      "last_batch_size": 48,
      "loop_label_template": "× 每轮 {batches} 个 batch / × {epochs} 个 epoch",
      "task_ids": ["fashion_dataset", "dataloader_batch", "simple_mlp", "cross_entropy", "train_loop", "eval_loop"],
      "bindings": {
        "forward": {
          "node_id": "lab02.forward",
          "title": "SimpleMLP 前向传播",
          "progress_ids": ["simple_mlp"],
          "reuse_note": null,
          "L1_what": "把每张 28×28 图像展平为 784 维向量，经隐藏层提取特征。",
          "L2_shape": {
            "inputs": [
              { "name": "images", "dtype": "float32", "dims": [[64, "batch"], [1, "channel"], [28, "height"], [28, "width"]] }
            ],
            "outputs": [
              { "name": "flat",   "dtype": "float32", "dims": [[64, "batch"], [784, "feature"]] },
              { "name": "hidden", "dtype": "float32", "dims": [[64, "batch"], [256, "feature"]] }
            ],
            "changed_roles": ["channel", "height", "width", "feature"],
            "note": "Flatten 保留批次维 B，把 1×28×28 摊成 784，再压缩到 256。"
          },
          "L3_view": {
            "kind": "flatten_mlp",
            "trace_key": "forward",
            "probe_id": null,
            "caption": "选中样本的 784 维展平条（28 行分段）与 256 维 ReLU 激活"
          },
          "L4_api": [
            {
              "sig": "nn.Flatten(start_dim=1, end_dim=-1)",
              "params": [["start_dim", "从第 1 维开始展平，保留第 0 维 B"]],
              "line": "nn.Flatten(),",
              "ref": "lab02.mlp"
            },
            {
              "sig": "nn.Linear(in_features, out_features)",
              "params": [["in_features", "输入维度 784"], ["out_features", "隐藏单元数 256"]],
              "line": "nn.Linear(784, hidden_dim),",
              "ref": "lab02.mlp"
            }
          ],
          "L5_code": {
            "ref": "lab02.mlp",
            "solution_ref": "sol.lab02.mlp",
            "file": "labs/02_mlp_mnist_pipeline.ipynb",
            "symbol": "SimpleMLP",
            "todo_hint": "补全 __init__ 与 forward，并删除 return 后的占位 raise。"
          },
          "L6_tips": {
            "pitfall": "展平不会打乱样本顺序；训练期 Dropout 会随机置零部分隐藏单元。",
            "cpp": "相当于按行把二维图像数组拷贝成长度为 784 的一维 float 缓冲区，再做矩阵乘。"
          }
        }
      }
    }
  ],
  "capsules": [
    {
      "id": "pre",
      "side": "left",
      "label": "前置原理 · Lab 01",
      "short_label": "Lab 01",
      "tracks": [
        {
          "id": "pre_layout",
          "title": "张量布局",
          "loop": null,
          "nodes": [
            {
              "node_id": "pre.raw_nhwc",
              "short": "原像素",
              "icon": "grid",
              "title": "原始 RGB 像素批次（NHWC）",
              "progress_ids": ["raw_nhwc_tensor"],
              "reuse_note": null,
              "L1_what": "...",
              "L2_shape": { "inputs": [], "outputs": [], "changed_roles": [], "note": "..." },
              "L3_view": { "kind": "probe_view", "trace_key": null, "probe_id": "lab01_preprocess", "caption": "独立样例：NHWC 原始切片" },
              "L4_api": [],
              "L5_code": { "ref": "lab01.preprocess", "solution_ref": "sol.lab01.preprocess", "file": "labs/01_tensor_and_autograd.ipynb", "symbol": "raw_batch", "todo_hint": "..." },
              "L6_tips": { "pitfall": "...", "cpp": "..." }
            }
          ]
        },
        {
          "id": "pre_autograd",
          "title": "Autograd 闭环",
          "loop": { "from": "pre.sgd_step", "to": "pre.linear_forward", "label": "× 200 步梯度下降" },
          "nodes": [ /* pre.linear_forward, pre.mse_loss, pre.autograd_backward, pre.sgd_step */ ]
        }
      ]
    },
    {
      "id": "live",
      "side": "right",
      "label": "训练之后 · 实机推理",
      "short_label": "实机推理",
      "tracks": [
        {
          "id": "live_loop",
          "title": "逐帧推理与控制",
          "loop": { "from": "live.control", "to": "live.capture", "label": "× 60 FPS 逐帧循环" },
          "nodes": [ /* live.capture, live.roi, live.predict, live.control */ ]
        }
      ]
    }
  ]
}
```

**字段类型约束**：
- `Port.dims`: `Array<[number | string, DimRole]>`（如 `[64, "batch"]` 或 `["B", "batch"]`；标量用 `[]`）。
- `L3_view.kind` 完整枚举（共 12 种：主轴 11 种 + 胶囊 `probe_view` 1 种）：
  `"image_raw" | "dataset_sample" | "transform_compare" | "batch_stack" | "flatten_mlp" | "fmap_strip" | "logits_bars" | "loss_scalar" | "grad_panel" | "param_delta" | "eval_branch" | "probe_view"`（前端 `views/index.js` 完整注册，其中 `image_raw` 与 `dataset_sample` 共用 `views/image_raw.js`）。
- `L5_code.solution_ref`: `string | null`（仓库提供代码无单独参考版时为 `null`）。

---

### 3.3 `GET /api/v3/progress`

轻量动态扫描接口。每次请求重新扫描本地已保存文件，计算 `revision` 指纹并返回所有槽位状态与推荐落点。

**响应 JSON Schema 与示例**：

```jsonc
{
  "schema_version": 3,
  "revision": "f4c9a12b8e01",
  "scanned_at": "2026-12-16T04:55:00+00:00",
  "tasks": {
    "fashion_dataset":  { "status": "completed",   "note": "已找到实现。" },
    "dataloader_batch": { "status": "completed",   "note": "已找到实现。" },
    "simple_mlp":       { "status": "in_progress", "note": "已填写部分实现，仍有待完成的任务。" },
    "cross_entropy":    { "status": "completed",   "note": "已找到实现。" },
    "train_loop":       { "status": "upcoming",    "note": "尚待填写学习任务。" },
    "eval_loop":        { "status": "upcoming",    "note": "尚待填写学习任务。" }
    /* 完整包含 scanner.py 的全部 28 个任务 ID */
  },
  "slot_status": {
    "lab02": {
      "raw": "ready", "dataset": "completed", "transform": "ready",
      "batch": "completed", "forward": "in_progress", "logits": "in_progress",
      "loss": "completed", "backward": "upcoming", "step": "upcoming", "evaluate": "upcoming"
    },
    "lab03": {
      "raw": "ready", "dataset": "ready", "transform": "ready",
      "batch": "ready", "forward": "upcoming", "logits": "upcoming",
      "loss": "ready", "backward": "ready", "step": "ready", "evaluate": "ready"
    },
    "v1": {
      "raw": "ready", "dataset": "upcoming", "transform": "upcoming",
      "batch": "ready", "forward": "upcoming", "logits": "upcoming",
      "loss": "upcoming", "backward": "upcoming", "step": "upcoming", "evaluate": "upcoming"
    }
  },
  "capsule_status": {
    "pre": {
      "overall": "completed",
      "nodes": {
        "pre.raw_nhwc": "completed",
        "pre.preprocess": "completed",
        "pre.linear_forward": "completed",
        "pre.mse_loss": "completed",
        "pre.autograd_backward": "completed",
        "pre.sgd_step": "completed"
      }
    },
    "live": {
      "overall": "ready",
      "nodes": {
        "live.capture": "ready",
        "live.roi": "ready",
        "live.predict": "ready",
        "live.control": "ready"
      }
    }
  },
  "stage_summary": {
    "lab02": { "done": 3, "total": 6, "status": "in_progress", "label": "Lab 02 · 3/6" },
    "lab03": { "done": 0, "total": 4, "status": "upcoming",    "label": "Lab 03 · 0/4" },
    "v1":    { "done": 0, "total": 6, "status": "upcoming",    "label": "V1 · 0/6" }
  },
  "data_status": {
    "lab02": { "mode": "real",      "available": true,  "batches": 94,   "note": "本地 Fashion-MNIST（6000 训练 / 1000 验证）" },
    "lab03": { "mode": "synthetic", "available": false, "batches": 125,  "note": "未下载本地 CIFAR-10，当前使用合成示意图像" },
    "v1":    { "mode": "synthetic", "available": false, "batches": null, "note": "尚未采集 V1 切片数据，当前使用合成示意切片" }
  },
  "warnings": {
    "lab02.batch": null /* 当 val_loader 误设 shuffle=True 时填入 scanner 的中文提示 */
  },
  "recommended": {
    "stage": "lab02",
    "slot": "forward",       /* 见 §1-D1 裁决：规则化为 forward，或特判为 backward */
    "node_id": "lab02.forward",
    "reason": "当前阶段最靠前的未完成任务"
  }
}
```

**状态枚举固定 4 值**：`"completed" | "in_progress" | "upcoming" | "ready"`（与 `brief.md:56` 四种状态点 1:1 对应）。

---

### 3.4 `POST /api/v3/trace`

单次请求返回某阶段一个锁定样本在全部 10 个槽位的完整追踪快照。前端切换槽位时**零额外网络请求**。

**请求 JSON Schema**：

```jsonc
{
  "stage": "lab02",                              // 必填："lab02" | "lab03" | "v1"
  "pick": {
    "by": "class",                               // 必填："class" | "index" | "random"
    "value": 9                                   // by="class" 时 0..K-1 整数；by="index" 时 0..train_size-1 整数；by="random" 时必须为 null
  },
  "seed": 42,                                    // 可选，默认 42；严格 int，范围 0..2147483647（拒绝 bool/float）
  "revision": "f4c9a12b8e01"                     // 可选；传入且与当前 revision 不一致时返回 409
}
```

**校验规则**：
- 顶层仅允许 `{"stage", "pick", "seed", "revision"}`；`pick` 仅允许 `{"by", "value"}`；存在未知字段返 `400 unknown_field`。
- `by="class"` 时 `value` 必须为严格 `int` 且 `0 <= value < K`；`by="index"` 时 `0 <= value < train_size`；`by="random"` 时 `value` 必须为 `null`。

**响应 JSON Schema 与示例（以 `lab02` 为例，同时注明 `lab03`/`v1` 差异字段）**：

```jsonc
{
  "schema_version": 3,
  "stage": "lab02",
  "revision": "f4c9a12b8e01",
  "data_mode": "real",                           // "real" | "synthetic"（Lab 02 永远为 "real"，缺数据返 422）
  "seed": 42,
  "model_state": "random_init",
  "elapsed_ms": 14,
  "summary_badges": {
    "has_reference_fallback": true,
    "reference_slots": ["forward", "logits", "backward", "step", "evaluate"],
    "is_synthetic_data": false
  },
  "origins": {
    "raw":       { "impl": "repo",      "reason_code": null,         "reason": null },
    "dataset":   { "impl": "learner",   "reason_code": null,         "reason": null },
    "transform": { "impl": "repo",      "reason_code": null,         "reason": null },
    "batch":     { "impl": "builtin",   "reason_code": null,         "reason": "使用固定种子教学选批，确保选中样本位于批次内" },
    "forward":   { "impl": "reference", "reason_code": "incomplete", "reason": "SimpleMLP 扫描为进行中（forward 残留占位 raise），使用参考实现" },
    "logits":    { "impl": "reference", "reason_code": "incomplete", "reason": "同 forward，使用参考实现 SimpleMLP" },
    "loss":      { "impl": "learner",   "reason_code": null,         "reason": null },
    "backward":  { "impl": "reference", "reason_code": "todo",       "reason": "train_one_epoch 扫描未完成（残留占位 raise），使用参考实现" },
    "step":      { "impl": "reference", "reason_code": "todo",       "reason": "同 backward，使用参考实现" },
    "evaluate":  { "impl": "reference", "reason_code": "todo",       "reason": "evaluate 扫描未完成（残留占位 raise），使用参考实现" }
  },
  "sample": {
    "index": 0,
    "label": 9,
    "label_name": "短靴",
    "label_en": "Boot",
    "selected_pos": 13,                          // 该样本在 64 张批次中的槽位下标 0..63
    "split": "train",
    "subset_size": 6000,
    "class_count_in_subset": 602
  },
  "steps": {
    "raw": {
      "shape": [28, 28],                         // Lab02: [28,28]; Lab03: [32,32,3]; V1: [64,64,3]
      "channels": 1,                             // 1 或 3
      "height": 28,
      "width": 28,
      "dtype": "uint8",
      "data_url": "data:image/png;base64,...",   // 原始分辨率无损 PNG
      "matrix": [0, 0, "... 共 784 个 0..255 整数"], // channels==1 时必填；channels==3 时为 null（前端由 Canvas 读取精确 uint8 RGB）
      "stats": { "min": 0, "max": 255, "mean": 97.25, "per_channel": null }
    },
    "dataset": {
      "index": 0,
      "label": 9,
      "label_name": "短靴",
      "subset_size": 6000,
      "class_count": 602,
      "class_names": ["T 恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"],
      "return_signature": "(Tensor(1, 28, 28), int)"
    },
    "transform": {
      "ops": ["ToTensor()", "Normalize(mean=(0.5,), std=(0.5,))"],
      "norm_mean": [0.5],                        // RGB 阶段为 3 元浮点数组
      "norm_std": [0.5],
      "unit_stats": { "min": 0.0, "max": 1.0, "mean": 0.381 },
      "normalized": {
        "shape": [1, 28, 28],                    // Lab02: [1,28,28]; Lab03: [3,32,32]; V1: [3,64,64]
        "dtype": "float32",
        "stats": { "min": -1.0, "max": 1.0, "mean": -0.237, "per_channel": null },
        "matrix": [-1.0, -1.0, "... 共 784 个保留 3 位小数浮点"] // channels==1 必填；channels==3 时为 null
      },
      "after_preview_url": "data:image/png;base64,..." // 反标准化/可视化的变换后预览图（反映 ColorJitter/Affine 等增强）
    },
    "batch": {
      "batch_size": 64,
      "selected_pos": 13,
      "indices": [412, 5810, "... 共 64 个子集索引，其中 indices[13] == sample.index"],
      "labels": [2, 7, "... 共 64 个类别 ID，其中 labels[13] == sample.label"],
      "class_histogram": [5, 7, 6, 8, 5, 6, 7, 6, 7, 7],
      "x_stats": { "shape": [64, 1, 28, 28], "dtype": "float32", "min": -1.0, "max": 1.0, "mean": -0.428 },
      "y_stats": { "shape": [64], "dtype": "int64", "min": 0, "max": 9 },
      "sheet": {
        "data_url": "data:image/png;base64,...", // 8×8 行优先拼图 PNG（64 张真实样本缩略图）
        "cols": 8,
        "rows": 8,
        "tile_size": 28                          // Lab02: 28；Lab03/V1: 32（确保拼图 PNG ≤ 50 KiB）
      },
      "sampler_note": "教学选批（固定 seed 含当前样本 + 63 张无放回样本），其余 63 张同样参与本步损失与梯度计算"
    },
    "forward": {
      "arch": "mlp",                             // "mlp"（Lab 02）| "cnn"（Lab 03 / V1）
      "mode": "train",
      "dropout_p": 0.2,
      /* arch == "mlp" 时填写 mlp 对象，cnn 为 null */
      "mlp": {
        "flat": [-1.0, "... 选中样本 784 维，保留 3 位小数"],
        "hidden": [0.0, 0.412, "... 选中样本 256 维 post-ReLU，保留 3 位小数"],
        "active_ratio": 0.508,
        "layers": [
          { "name": "Flatten",      "in_shape": [64, 1, 28, 28], "out_shape": [64, 784], "params": 0 },
          { "name": "Linear(1)",    "in_shape": [64, 784],       "out_shape": [64, 256], "params": 200960 },
          { "name": "ReLU+Dropout", "in_shape": [64, 256],       "out_shape": [64, 256], "params": 0 },
          { "name": "Linear(2)",    "in_shape": [64, 256],       "out_shape": [64, 10],  "params": 2570 }
        ]
      },
      /* arch == "cnn" 时填写 cnn 对象，mlp 为 null */
      "cnn": null
      /* cnn 对象结构（Lab 03 / V1）：
      {
        "stages": [
          {
            "name": "stage1",
            "shape": [64, 32, 16, 16],
            "dims": [[64,"batch"],[32,"channel"],[16,"height"],[16,"width"]],
            "stats": { "min": 0.0, "max": 2.14, "mean": 0.31 },
            "channel_previews": [
              { "channel": 0, "data_url": "data:image/png;base64,..." } // 前 4 通道灰度归一化预览 PNG
            ]
          }
        ],
        "pooled_shape": [64, 128, 1, 1],
        "pooled_vector": [0.12, "... 选中样本 128 或 256 维，保留 3 位小数"]
      }
      */
    },
    "logits": {
      "batch_shape": [64, 10],
      "dtype": "float32",
      "batch_stats": { "min": -0.61, "max": 0.58, "mean": -0.01 },
      "values": [0.082, -0.141, 0.219, -0.055, 0.014, 0.132, -0.204, 0.071, -0.098, 0.044],
      "probs":  [0.107,  0.085, 0.122,  0.093, 0.100, 0.112,  0.080, 0.105,  0.089, 0.103],
      "true_label": 9,
      "pred_label": 2,
      "correct": false,
      "class_names": ["T 恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"],
      "note": "随机初始化模型尚未学习，各类概率接近均匀分布 1/10（10%）"
    },
    "loss": {
      "criterion": "CrossEntropyLoss",
      "batch_loss": 2.3342,
      "sample_loss": 2.2731,                     // 选中样本未加权 -log(probs[true_label])
      "sample_weighted_loss": null,              // V1 启用类别权重时返回该样本加权前参考说明或权重值
      "true_prob": 0.103,
      "ln_k": 2.3026,                            // ln(10) 或 ln(4) 随机猜测参考线
      "class_weights": null                      // V1 为 float[4]；Lab02/03 为 null
    },
    "backward": {
      "grad_clip_norm": null,                    // V1 为 1.0；Lab02/03 为 null
      "pre_clip_total_norm": 1.4821,
      "clipped": false,
      "layer_grads": [
        { "name": "net.1.weight", "param_count": 200704, "l2_norm": 1.1842, "max_abs": 0.0312 },
        { "name": "net.1.bias",   "param_count": 256,    "l2_norm": 0.0641, "max_abs": 0.0108 },
        { "name": "net.4.weight", "param_count": 2560,   "l2_norm": 0.8713, "max_abs": 0.0914 },
        { "name": "net.4.bias",   "param_count": 10,     "l2_norm": 0.1422, "max_abs": 0.0721 }
      ],
      "first_layer_grad": {
        "param_name": "net.1.weight",
        "unit_index": 37,                        // Lab02: 选中样本 ReLU 后激活最大的隐藏单元(全0则取0)；CNN: 0
        "shape": [28, 28],                       // Lab02: [28, 28]；Lab03/V1: [3, 3]
        "slice_label": "net.1.weight.grad[37].reshape(28, 28)",
        "values": [0.00124, -0.00083, "... 行优先有符号浮点，保留 5 位小数"],
        "min": -0.0142,
        "max": 0.0158,
        "abs_max": 0.0158,
        "scope_note": "该热力图是整批 64 张样本平均损失对第 37 号隐藏单元输入权重的导数，并非单张图片的重要性图"
      }
    },
    "step": {
      "optimizer": "AdamW(lr=1e-3)",
      "loss_before": 2.3342,                     // 严格等于 steps.loss.batch_loss
      "loss_after": 1.9085,                      // 同批、同 RNG（同 Dropout 掩码）、原 BN buffers 复算
      "loss_delta": -0.4257,                     // after - before
      "loss_decrease": 0.4257,                   // before - after（允许负值）
      "total_delta_norm": 0.4512,
      "layer_deltas": [
        { "name": "net.1.weight", "delta_l2": 0.4481, "weight_l2": 9.214, "rel_change": 0.0486 },
        { "name": "net.1.bias",   "delta_l2": 0.0160, "weight_l2": 0.321, "rel_change": 0.0498 },
        { "name": "net.4.weight", "delta_l2": 0.0506, "weight_l2": 1.825, "rel_change": 0.0277 },
        { "name": "net.4.bias",   "delta_l2": 0.0032, "weight_l2": 0.109, "rel_change": 0.0294 }
      ],
      "example_param": {
        "name": "net.1.weight",
        "coord": [37, 405],
        "before": 0.02145,
        "after": 0.02045,
        "delta": -0.00100
      },
      "replay_note": "在相同批次与相同 Dropout 掩码下复算更新后损失，仅反映单步局部下降，不代表模型已收敛"
    },
    "evaluate": {
      "split": "val",
      "batch_size": 64,
      "val_loss": 2.0960,                        // Lab 03 为 null（遵循 Lab 03 原验证循环仅算准确率）
      "val_acc": 0.2500,
      "val_macro_f1": null,                      // V1 为 float；Lab 02/03 为 null
      "params_unchanged": true,
      "buffers_unchanged": true,
      "sample": {
        "index": 0,
        "label": 9,
        "label_name": "短靴",
        "pred_label": 9,
        "pred_name": "短靴",
        "data_url": "data:image/png;base64,...",
        "logits": [0.02, "... 10 个浮点"],
        "probs":  [0.09, "... 10 个浮点"]
      },
      "note": "仅演示验证集第 1 批（64 张），未改动模型权重与 BN 统计量；不代表整轮验证精度"
    }
  }
}
```

> 响应体积预算：Lab 02 约 45–60 KiB，Lab 03 / V1 约 70–120 KiB，硬上限 ≤ 512 KiB。

---

### 3.5 `GET /api/v3/snippet`

专为第 ⑤ 层源码预览与第 ④ 层代码引用提供只读片段，**按注册表 `ref` 查表**，不接受任意文件路径，不扩大 V2 `/api/source` 的目录白名单。

**查询参数**：
- `ref`（必填，单值）：必须在 `v3_catalog.SNIPPET_REGISTRY` 中注册（否则 `404 not_found`）。支持学习者代码 `ref`（如 `lab02.mlp`、`v1.cnn`）与参考答案 `ref`（如 `sol.lab02.mlp`、`sol.v1.cnn`）。
- `revision`（可选，单值）：传入且不等于当前 `revision` 时返回 `409 revision_stale`。
- 存在重复参数或未知参数返 `400 bad_request`。

**响应 JSON Schema 与示例**：

```jsonc
{
  "schema_version": 3,
  "ref": "lab02.mlp",
  "revision": "f4c9a12b8e01",
  "file": "labs/02_mlp_mnist_pipeline.ipynb",
  "symbol": "SimpleMLP",
  "kind": "notebook_cell",                       // "notebook_cell" | "python_symbol"
  "cell": 8,                                     // notebook 按全部 cells 从 1 计；.py 为 null
  "start_line": 1,                               // 单元内或文件内 1-based 闭区间
  "end_line": 21,
  "todo_lines": [19],                            // 相对于 content 的 1-based 行号（含 TODO 占位或残留 raise NotImplementedError）
  "content": "class SimpleMLP(nn.Module):\n    ...", // 仅纯代码，不含 notebook 输出或元数据
  "has_unreachable_stub": true                   // 存在 return 后残留的 raise NotImplementedError 时为 true
}
```

**已注册 `snippet_ref` 清单（完整固定）**：
- Lab 01：`lab01.preprocess`、`lab01.manual_sgd`、`lab01.optim_sgd` 及 `sol.*`
- Lab 02：`lab02.setup`、`lab02.loader`、`lab02.mlp`、`lab02.train_call`、`lab02.train_fn`、`lab02.eval_fn` 及 `sol.*`
- Lab 03：`lab03.setup`、`lab03.cnn`、`lab03.loop` 及 `sol.*`
- V1：`v1.dataset_scan`、`v1.dataset_cls`、`v1.transforms`、`v1.train_loader`、`v1.cnn`、`v1.class_weights`、`v1.train_fn`、`v1.eval_fn` 及 `sol.*`（`v1.train_loader` 为仓库提供无 `sol.*`）
- Live：`live.capture`、`live.roi`、`live.predict`、`live.control`（仓库提供，无 `sol.*`）

---

### 3.6 `POST /api/probe` 与 V2 兼容端点

- `POST /api/probe`、`GET /api/state`、`GET /api/source` 的请求格式、响应键集、错误状态与安全边界**100% 维持 V2 现状不变**（参见 `tests/test_viz.py`）。
- 仅在 V3 胶囊节点第 ③ 层展开时由前端调用 `POST /api/probe`（先试 `mode: "auto"`，若 `learner_not_implemented == true` 则前端自动再请求 `mode: "solution"` 并显示「独立样例 · 参考实现」徽标）。

---

## §4 追踪计算流程与降级逻辑

### 4.1 数据加载策略

1. **项目根目录解析**：统一以 `server` 传入的 `project_root`（`Path(project_root).resolve()`）为根，测试可注入临时目录。
2. **Lab 02（Fashion-MNIST，强制真实数据，永不合成）**：
   - 依次查找 `<root>/labs/_lab_data/FashionMNIST/raw`、`<root>/_lab_data/FashionMNIST/raw`（仅认固定相对路径，不接受请求指定路径）。
   - 同时检查 `train-images-idx3-ubyte`、`train-labels-idx1-ubyte`、`t10k-images-idx3-ubyte`、`t10k-labels-idx1-ubyte`（每个优先裸 IDX，其次 `.gz`）。
   - 严格校验：image magic `== 2051`、label magic `== 2049`、尺寸 `== (28, 28)`、图签计数一致且训练 `>= 6000` / 验证 `>= 1000`、实际读出字节数完全匹配、标签值全部在 `0..9`。
   - 保留 `uint8` 原始数组（训练前 6000 张、验证前 1000 张）与 `int64` 标签，按 4 个文件的 `(mtime_ns, size)` 进程内缓存。
   - **缺损处理**：任一必需文件缺失返回 `422`（`code: "data_missing"`），格式或校验失败返回 `422`（`code: "data_invalid"`），附本地修复提示（不尝试联网下载，绝不回退合成图）。
   - **无 `torchvision` 兜底**：变换等价纯 PyTorch 实现：`unit = raw.float().div(255.0)`、`norm = unit.sub(0.5).div(0.5)` 并补通道维 `(1, 28, 28)`，不依赖 `torchvision`。
3. **Lab 03（CIFAR-10）**：
   - 若 `<root>/labs/_lab_data/cifar-10-batches-py` 完整存在且 `torchvision` 可用：用 `CIFAR10(..., download=False)` 读取真实训练前 8000 / 验证前 1000 张，`data_mode = "real"`；目录存在但文件损坏返 `422 data_invalid`。
   - 否则用固定种子生成确定性合成 RGB PIL 图像库（32×32，每类 16 张共 160 张训练 + 每类 8 张共 80 张验证，按类别 ID 改变几何主体形状、底色与位置纹理，清晰可辨但明确标注「示意图形，非真实 CIFAR-10 照片」），走相同 `train_tf`/`eval_tf`（均值 `(0.4914, 0.4822, 0.4465)`、标准差 `(0.2470, 0.2435, 0.2616)`），`data_mode = "synthetic"`。
4. **V1 训练（Muse Dash 4 分类）**：
   - 读取 `configs/v1_train.yaml` 中的 `data.train_dir` / `data.val_dir`（相对于 `<root>` 且校验在 `<root>` 内）。若两个目录均存在且非空图像数满足训练 ≥ 1、验证 ≥ 1：用 `MuseDashWindowDataset` 加载，`data_mode = "real"`。
   - 否则在临时目录/内存生成确定性合成 96×96 RGB 切片库（复用并扩展 `prober._glyph` 的 4 类轨道图形加种子微扰；训练集按真实不平衡分布生成 `empty: 32, hit: 16, gear: 16, hold: 16` 共 80 张，验证集 64 张），从而真实演示 `compute_class_weights(power=0.5)` 权重差异！走相同 `build_train_transform(64, aug_cfg)` / `build_eval_transform(64)` 与 ImageNet 标准化，`data_mode = "synthetic"`。

### 4.2 随机流隔离与样本选批

- 串行锁：`/api/v3/trace` 与 `/api/probe` 共用同一把 `_COMPUTE_LOCK`，执行期间固定 `torch.set_num_threads(1)` 并在退出时恢复原线程数与全局 RNG 状态（`torch.random.fork_rng(devices=[])`）。
- 3 条独立 CPU 随机流（绝不互相污染）：
  - `g_sample = torch.Generator().manual_seed(seed)`：样本与批次抽样；
  - `g_init = torch.Generator().manual_seed(seed + 1)`：模型参数初始化（通过局部 `torch.manual_seed(seed + 1)`）；
  - `g_step = torch.Generator().manual_seed(seed + 2)`：训练步内随机性（Dropout 掩码与训练增强）。
- **选批规则**：
  - `pick.by == "class"`：在该类别于训练集中的所有下标中，用 `g_sample` 均匀抽取 1 张（固定 `seed=42` 时每次结果完全一致）；
  - `pick.by == "index"`：直接锁定 `index`；
  - `pick.by == "random"`：在 `0..train_size-1` 中用 `g_sample` 均匀抽取 1 张；
  - 从剩余下标中无放回抽取 `batch_size - 1` 张（Lab 02/03/V1 均为 63 张），合并后用 `g_sample` 打乱，记录锁定样本的槽位 `selected_pos ∈ [0, 63]`；
  - 构造**长度仅为 1 批**的固定 `batch_sampler` 的 `DataLoader(..., num_workers=0)`；验证批固定取验证集顺序前 `min(64, val_size)` 张。
- 每次请求均从全新初始化模型执行单步，绝不续训、绝不落盘权重。

### 4.3 逐组件实现选择、单步 Hook 截获与降级重跑

1. **组件加载白名单**：
   - Lab 02：从 `labs/02_mlp_mnist_pipeline.ipynb` 与 `solutions/labs/02_mlp_mnist_pipeline_solution.ipynb` AST 仅提取最后有效定义 `SimpleMLP`、`train_one_epoch`、`evaluate`（注入 `torch`、`nn`，保留 `@torch.inference_mode()` 装饰器）；禁止执行顶层下载、训练或过拟合演示单元。
   - Lab 03：从 `03` 对应 notebook 提取 `_conv_block`、`MiniCIFARCNN`；顶层训练/验证循环由固定单步适配器复现（`AdamW(lr=1e-3, weight_decay=1e-4)`，标 `impl: "builtin"`）。
   - V1：按 `src/` 与 `solutions/` 对应模块加载 `data.dataset`、`data.transforms`、`models.simple_cnn`、`engine.trainer`（复用 `prober._fresh_module` 隔离模块缓存）。
2. **准入门控**：
   - 仅当该组件对应的 `scanner.py` 任务状态为 **`completed`** 时，才尝试执行学习者实现；
   - 状态为 `upcoming` → 直接用参考实现，`reason_code = "todo"`；
   - 状态为 `in_progress` → 直接用参考实现，`reason_code = "incomplete"`（若检测到 `return` 后残留 `raise NotImplementedError`，`reason` 明确提示删除该占位行）。
3. **单步 Hook 截获与契约校验**：
   - 在 `model` 上注册临时 forward hook（捕获 `flat`/`hidden`/`stages`/`pooled`/`logits`）、在 `criterion` 上注册 forward hook（捕获 `batch_loss`）、在 `optimizer.step` 前后快照参数，并记录 `zero_grad → forward → backward → step` 调用次序与 `model.training == True`。
   - 返回或异常退出前在 `finally` 中**强制移除全部 hook**，所有保存张量立即 `.detach().cpu()`，禁止持有计算图。
   - 校验项：无异常、输出形状精确匹配 `(B, K)`、所有张量/损失/梯度均为有限数（无 NaN/Inf）、训练步确实发生了梯度写入与参数更新（`total_delta_norm > 0`）、验证步保持 `model.eval()` 且参数与 BN `running_mean`/`running_var` 零改动。
4. **整步回滚重跑（禁止拼装半成品）**：
   - 若某学习者组件在执行或契约校验中失败，记录该组件 `impl = "reference"` 及具体脱敏 `reason_code`（`runtime_error` / `contract_violation` / `missing_symbol`），**丢弃本轮全部中间结果，重置同一初始种子与模型初态**，用参考版替换失败组件后重跑完整单步。
   - 若无法定位具体失败组件，最多全量回退至纯参考实现重试 1 次；参考实现仍失败则返回 `422 trace_failed`（绝不悄悄拼接两轮状态，也绝不改写进度扫描状态）。
5. **可比 `loss_after` 复算**：
   - 在进入训练前向之前保存 CPU RNG 状态 `rng_before` 与模型全部 buffers 副本 `buffers_before`；
   - 训练步完成 `optimizer.step()` 后，构造模型副本（拥有更新后的参数，恢复 `buffers_before` 与 `model.train()` 模式），恢复 `rng_before`，在 `torch.no_grad()` 下用同一训练批重新前向并算 `criterion`，得到 `loss_after`（保证 Dropout 掩码与 BN 统计与 `loss_before` 完全可比，且不二次污染真实模型的 BN buffers）；
   - 最后用**真正更新后的模型**执行 `evaluate` 验证批，核对 `params_unchanged == true` 与 `buffers_unchanged == true`。
6. **缓存**：进程内 LRU 缓存（容量 32），键为 `(stage, pick.by, pick.value, seed, revision)`；一旦本地代码或数据变化导致 `revision` 改变，旧缓存自动失效。

---

## §5 进度映射、`revision` 与推荐规则

### 5.1 `revision` 指纹计算

`revision` 为 12 位十六进制 SHA-256 截断摘要，输入包括：
1. 全部被扫描文件的相对路径、存在性、`mtime_ns`、`size`：`labs/01..03*.ipynb`、`src/data/{dataset,transforms}.py`、`src/models/simple_cnn.py`、`src/engine/trainer.py`、`configs/v1_train.yaml`；
2. 本地数据目录关键文件的存在性与 `(mtime_ns, size)`（Fashion-MNIST 4 个 IDX 文件、CIFAR-10 标志文件、V1 `train_dir`/`val_dir` 目录状态）。
3. 计算耗时 < 2 ms，不读文件内容（仅 `stat`）。

### 5.2 任务状态向 Slot 状态的合成规则

设某节点（slot 或 capsule node）映射的任务列表为 `progress_ids`：
- `progress_ids` 为空 → `"ready"`；
- 取各任务在 `scanner.py` 中的 `status`，过滤掉 `"ready"` 后记为集合 $S$：
  - 若 $S$ 为空 → `"ready"`；
  - 若 $S$ 全为 `"completed"` → `"completed"`；
  - 若 $S$ 全为 `"upcoming"` → `"upcoming"`；
  - 否则（含 `"in_progress"` 或既有 `"completed"` 又有 `"upcoming"`）→ `"in_progress"`。
- **阶段完成计数（`stage_summary`）**：按该阶段去重后的 `stage.task_ids` 统计（只计非 `"ready"` 的学习任务），绝不按主轴圆点数重复计数。当前工作树实测：Lab 02 `3/6`、Lab 03 `0/4`、V1 `0/6`。

### 5.3 默认聚焦与「建议下一步」规则

- **阶段选择**：按 `["lab02", "lab03", "v1"]` 顺序选第一个 `status ∈ {"in_progress", "upcoming"}` 的阶段；全部完成则选 `"lab02"`。
- **槽位选择（对应 §1-D1 裁决点，代码通过单一常量 `PREFER_LAB02_TRAIN_LOOP_FOCUS: bool` 控制）**：
  - **方案 A（推荐 · 通用规则，`False`）**：按主轴顺序 `raw → ... → step → evaluate` 选第一个 `status ∈ {"in_progress", "upcoming"}` 的 slot（当前工作树落在 `lab02.forward`）；若全完成则落在 `batch`。
  - **方案 B（兼容 brief 字面验收，`True`）**：当阶段为 `lab02` 且 `dataloader_batch == "completed"` 且 `train_loop != "completed"` 时优先 `lab02.backward`，否则回退方案 A。
- **前端行为约束**：
  - 仅在首次页面加载时自动定位到 `recommended`；
  - 后续用户手动点「同步进度」或切回浏览器窗口触发刷新时，**更新状态点与推荐呼吸标记，绝不强行跳走用户当前选中的阶段或槽位**；
  - 推荐节点的呼吸动效**仅轻呼吸一次**（尊重 `prefers-reduced-motion: reduce`）。

---

## §6 防拥挤文案长度预算（机器强校验）

为落实 `brief.md:49-54` 的硬约束，所有静态文案在 `v3_catalog.py` 源头受单测强制卡控（按去首尾空白后的 Unicode 字符数计数）：

| 字段 | 上限 | 默认展开 | 说明 |
| :--- | :---: | :---: | :--- |
| `slot.short` / 胶囊节点 `short` | ≤ 4 汉字（或 ≤ 8 ASCII） | 主轴常驻 | 960px 横向防溢出 |
| `L1_what`（① 这步干嘛） | ≤ 45 字 | 是 | 1–2 行一句话说清 |
| `L2_shape.note`（② 形状变化） | ≤ 45 字 | 是 | 聚焦变化的维度 |
| `L3_view.caption`（③ 图注） | ≤ 40 字 | 是 | 仅 1 行辅助图题 |
| `reuse_note`（若有） | ≤ 35 字 | 是 | 仅复用灰槽出现 |
| `L4_api`（④ 关键函数） | ≤ 3 条，每条参数说明 ≤ 30 字 | 否（折叠） | 必须含本项目实际调用行 |
| `L5_code.todo_hint`（⑤ 你的代码） | ≤ 45 字 | 否（折叠） | 简明指引 |
| `L6_tips.pitfall` / `L6_tips.cpp`（⑥ 避坑/C++） | 各 ≤ 70 字 | 否（折叠） | 明确分栏 |
| **单节点默认首屏文案总和**（①+②+③图注+`reuse_note`） | **≤ 160 字** | — | 结合动态徽标/图例后整屏稳控 ≤ 300 字 |

前端额外兜底：每层正文容器默认最多显示 2 行，超出行数时折叠并提供「展开更多」按钮；字号层级严格 ≤ 3 级（节点标题 / 层标题 / 正文），代码与张量形状一律等宽字体。

---

## §7 前端结构与交互契约

### 7.1 模块划分（零构建原生 ES Module）

所有静态文件均须显式注册到 `src/viz/server.py` 的 `_STATIC_FILES`：

```text
src/viz/web/
  index.html                 三块静态骨架：#topbar / #axis-bar（吸顶）/ #detail-pane
  styles.css                 样式入口（@import tokens / layout / components，保留 /styles.css 路由）
  app.js                     主入口（保留 /app.js 路由）：拉 course + progress → 定位 focus → 触发 trace → 绑定事件
  css/
    tokens.css               深浅色 token + 5 种维度色 token（由 Claude 视觉规范定值）
    layout.css               960px 半屏单栏无横滚、全屏居中留白、详情区第 ③ 层宽 > 50%
    components.css           主轴节点、胶囊、6 层卡片、状态点、单次呼吸动画
  js/
    api.js                   fetch 封装、AbortController 取消、requestId/revision 防乱序、409 自动重拉 progress
    store.js                 单一状态树 + 分区订阅（topbar / axis / detail-chrome / detail-visual / detail-code）
    axis.js                  吸顶主轴（10 槽、回环弧、轮末 eval 支线、样本追踪标记、推荐呼吸）+ 左右胶囊与返回面包屑
    detail.js                固定 6 层详情容器（①②③ 默认展开，④⑤⑥ 默认折叠，按需加载 snippet/probe）
    shape.js                 Port/dims → 逐数字着色渲染器（仅 semantic_color=true 染色）+ 输入→输出变化高亮
    trace_bar.js             ③ 层样本控制条（类别下拉、随机再抽、上一步/下一步、参考实现/示意角标）
    views/
      index.js               12 种 L3_view.kind → 视图模块映射表（含 unmount 清理）
      image_raw.js           raw / dataset：Canvas 原图 + H/W 维度色标尺 + C 标注 + 悬停像素值 + 类别索引条
      transform_compare.js   transform：归一化前后并排图 + 分布对比 + 悬停数值映射（uint8→[0,1]→norm）
      batch_stack.js         batch：由 batch.sheet 裁剪绘制 64 张叠放卡片（高亮 selected_pos，淡化其余 63 张）+ 8×8 全批切换
      flatten_mlp.js         Lab02 forward：784 维展平条（28 段，悬停反标原图坐标）+ 256 维 ReLU 激活柱
      fmap_strip.js          Lab03/V1 forward：逐级卷积特征图缩小条带 + 4 通道缩略图 + 池化向量
      logits_bars.js         logits：K 类别原始得分柱 + Softmax 概率切换 + 真值/预测高亮
      loss_scalar.js         loss：标量损失 + ln(K) 基线标尺 + 单样本 vs 整批 + V1 类别权重柱
      grad_panel.js          backward：各层梯度 L2 范数条 + 首层权重梯度有符号发散色热力图（28×28 或 3×3）
      param_delta.js         step：更新前后同批 loss 对比 + 各层 ΔW 范数 + 最大变化元素前后数值
      eval_branch.js         evaluate：独立验证批首图 + 得分柱 + 整批指标 + 参数/BN 未改确认条
      probe_view.js          胶囊节点：调用 /api/probe 渲染图像、张量摘要与柱状图（标「独立样例」）
```

### 7.2 唯一前端状态模型（`store.js`）

```ts
type State = {
  course: CoursePayload | null;
  progress: ProgressPayload | null;
  revision: string | null;

  // 视图定位（主轴与胶囊互斥，同一时间只展开一个节点）
  activeStage: "lab02" | "lab03" | "v1";
  activeSlot: SlotId;                           // 主轴当前槽位
  activeCapsule: null | "pre" | "live";         // 非空时替换主轴区域（见 §1-D2）
  activeCapsuleNode: string | null;             // 如 "pre.autograd_backward"

  // 样本追踪状态（按阶段缓存，切槽位不重算）
  pick: { by: "class" | "index" | "random"; value: number | null };
  seed: number;
  traceStatus: "idle" | "loading" | "ready" | "error";
  trace: TracePayload | null;
  traceError: { code: string; message: string } | null;
  traceSeq: number;                             // 单调递增，丢弃乱序迟到响应

  // 详情折叠层状态（切节点时重置为 ①②③ 展开、④⑤⑥ 折叠）
  openLayers: { L1: boolean; L2: boolean; L3: boolean; L4: boolean; L5: boolean; L6: boolean };

  // 按需加载缓存（revision 变化时清空）
  snippets: Record<string, SnippetPayload>;     // key = snippet ref
  probes: Record<string, ProbePayload>;         // key = probe_id
};
```

### 7.3 关键渲染与交互流程

1. **启动**：并行请求 `GET /api/v3/course` 与 `GET /api/v3/progress` → 立即渲染顶栏、吸顶主轴、默认焦点节点 ①② 层与 ③ 层骨架占位 → 紧接着自动发起 `POST /api/v3/trace`（`stage=activeStage`, `pick={by:"class", value:9}` 或 `value:0`, `seed=42`）填充第 ③ 层。
2. **切换槽位**：零网络请求；立即更新主轴选中态与样本追踪标记，重绘详情区 6 层，第 ③ 层直接从现有 `store.trace.steps[slot]` 渲染。
3. **切换阶段 / 更换样本 / 随机再抽**：`AbortController` 取消在途 trace 请求 → 清空旧 `trace` 显示加载态 → 递增 `traceSeq` → 发起新 `POST /api/v3/trace`（随机再抽时 `seed = (seed + 1) % 2147483647`）；响应到达时校验 `seq === traceSeq` 且 `revision` 匹配。
4. **409 过期处理**：任何 `trace` 或 `snippet` 返回 `409` 时，自动重拉 `GET /api/v3/progress` 更新 `revision`、清空 `snippets` 缓存并自动重试一次当前请求（保留用户当前选中的阶段/槽位）。
5. **展开第 ⑤ 层**：按需请求 `GET /api/v3/snippet?ref=...&revision=...`，使用 `textContent` 安全渲染源码并高亮 `todo_lines`；支持一键切换查看「参考实现」（请求 `solution_ref`）。
6. **键盘快捷键**：`←` / `→` 切换主轴槽位（自动步进追踪）；`Enter` 切换焦点折叠层；`R` 同步本地进度。
7. **防 XSS**：所有源码、路径、提示文案与服务端返回字符串一律通过 `textContent` 写入 DOM，禁止用 `innerHTML` 拼接动态文本。

---

## §8 测试清单（`tests/test_viz_v3.py`）

保留现有 `tests/test_viz.py`（24 测试 + 134 子测试）零改动全绿；新增 V3 测试套件覆盖以下 6 类检查：

1. **契约与拓扑完整性**：
   - `GET /api/v3/course` 返回 `schema_version == 3`；10 个 `slots` 顺序固定；3 阶段 × 10 槽位共 30 个 binding 全部存在；
   - `pre` 胶囊 2 条子轴共 6 节点、`live` 胶囊 1 条子轴共 4 节点；
   - 全部 `progress_ids` 均存在于 `scan_progress()` 的 28 个任务中，且 28 个任务 100% 被覆盖；
   - 所有 `Port.dims` 的 `role` 均在 `dim_roles` 中，仅 B/C/H/W/K 5 项 `semantic_color == True`；
   - 所有 `L3_view.kind` 均在 12 种支持集合中；所有 `snippet_ref` 与 `solution_ref` 均可被 `GET /api/v3/snippet` 解析且文件存在；所有胶囊 `probe_id` 均在 `list_probe_ids()` 中。
2. **防拥挤文案预算（机器检查）**：
   - 逐节点断言 §6 全部字数与条数上限（`short` ≤ 4 汉字、`L1_what` ≤ 45、`L2_shape.note` ≤ 45、`L3_view.caption` ≤ 40、`L4_api` ≤ 3 条、`L5_code.todo_hint` ≤ 45、`L6_tips` 各 ≤ 70、首屏默认可见文案总和 ≤ 160 字）。
3. **进度映射与推荐逻辑**：
   - 临时目录夹具复现当前 3/6 状态（含 `return` 后残留不可达 `raise`），校验去重分母（Lab02 `3/6`、Lab03 `0/4`、V1 `0/6`）；
   - 验证依次补全 `SimpleMLP`、`train_one_epoch`、`evaluate` 后状态点与 `recommended` 正确推进；
   - 验证 `val_loader shuffle=True` 警告正确写入 `warnings["lab02.batch"]`；
   - 修改文件后 `revision` 变化，旧 `revision` 调用 `/api/v3/trace` 与 `/api/v3/snippet` 返回 `409` 且带 `current_revision`。
4. **数据读取与追踪数值精确性**：
   - 裸 IDX / `.gz` 均可读取；无 `torchvision` 模拟下 Lab 02 仍成功；坏魔数、短读、标签越界、缺文件均返 `422` 且 Lab 02 永不回退合成图；
   - Lab 02 `pick={"by":"class","value":9}, seed=42` 连续两次请求响应逐字段完全相等；
   - 独立用纯 PyTorch 对照同种子单步：校验 `transform` 的 `0/255 → -1/1`、`batch` 含 64 个不重复索引且 `indices[selected_pos] == sample.index`、`logits`、单样本与整批 `CrossEntropyLoss`、各层梯度 L2、首层权重梯度切片、`AdamW` 更新差值及同掩码 `loss_after`（`atol=1e-6, rtol=1e-5`）；
   - 校验随机初始化 `batch_loss ∈ [1.6, 3.0]`、`total_delta_norm > 0`、`evaluate.params_unchanged == True`、`evaluate.buffers_unchanged == True`；
   - Lab 03 与 V1 在无本地数据时成功跑通全部 10 槽、`data_mode == "synthetic"`、PNG 头尾校验有效、响应字节数 ≤ 512 KiB。
5. **降级与隔离**：
   - 混合来源测试（如学习者完成 `SimpleMLP` 但未完成 `train_one_epoch`）：`forward`/`logits` 为 `learner`，`backward`/`step` 为 `reference`；
   - 注入学习者代码故障（抛异常、返回错形状、输出 NaN、漏调 `backward`/`step`、验证改参）：均干净降级并从同一初态重跑，结果与纯参考基线数值一致，不崩服务、不改进度；
   - 并发交错调用 `/api/probe` 与 `/api/v3/trace` 不串 RNG、不残留 hook。
6. **HTTP 安全边界与性能**：
   - 校验非本机 `Host`、重复 `Host`、异源 `Origin` 均返 `403` 且无 CORS 头；
   - 校验 `Transfer-Encoding`、非 JSON、重复 JSON 键、未知字段、`seed: true`（bool）、超 16 KiB 请求体分别返 `400/413/415`；
   - 校验 `/api/v3/snippet` 拒绝未注册 `ref`、重复参数，且返回内容不含 notebook `outputs` 或磁盘绝对路径；
   - 性能断言：Lab 02 热请求单次 < 1000 ms（目标 ≤ 500 ms），Lab 03 / V1 单次 < 3000 ms（目标 ≤ 2000 ms）。

---

## §9 文件改动清单与并行边界

### 9.1 文件改动总表

| 操作 | 文件路径 | 负责方 | 说明 |
| :---: | :--- | :---: | :--- |
| **新建** | `src/viz/v3_catalog.py` | GPT（后端） | V3 骨架、`dim_roles`、30 个 binding + 10 个胶囊节点 6 层文案、`SNIPPET_REGISTRY` |
| **新建** | `src/viz/v3_progress.py` | GPT（后端） | `revision` 指纹、任务→槽位映射、阶段去重计数、数据可用性检测、推荐焦点、安全 `get_snippet()` |
| **新建** | `src/viz/v3_tracer.py` | GPT（后端） | IDX 缓存读取器、Lab03/V1 合成图库、逐组件加载与回滚降级、单步 hook 追踪与同掩码复算、LRU 缓存 |
| **修改** | `src/viz/server.py` | GPT（后端） | 新增 `/api/v3/*` 路由、Origin/严格 JSON 安全校验、注册 V3 静态资源白名单、统一 `_COMPUTE_LOCK`；完整保留 V2 路由 |
| **重写** | `src/viz/web/index.html`、`styles.css`、`app.js` | Gemini（前端） | V3 三块骨架、样式入口、ES Module 入口（保留 3 个原 URL 路径） |
| **新建** | `src/viz/web/css/{tokens,layout,components}.css` | Gemini（前端，依 Claude 视觉规范） | 视觉 token、960px/全屏布局、组件样式 |
| **新建** | `src/viz/web/js/{api,store,axis,detail,shape,trace_bar}.js` | Gemini（前端） | 前端核心模块 |
| **新建** | `src/viz/web/js/views/{index,image_raw,transform_compare,batch_stack,flatten_mlp,fmap_strip,logits_bars,loss_scalar,grad_panel,param_delta,eval_branch,probe_view}.js` | Gemini（前端） | 视图注册表 + 11 个数据视图渲染模块（承接 12 种 `L3_view.kind`） |
| **新建** | `tests/test_viz_v3.py` | GPT（后端） | V3 全套自动化验收测试（待 §1-D3 批准） |
| **保留不动** | `src/viz/__init__.py`、`catalog.py`、`scanner.py`、`prober.py`、`tests/test_viz.py` | — | 保证 V2 兼容与既有 24 项测试零回归 |
| **禁止触碰** | `labs/`、`solutions/`、`src/{data,models,engine,controller,io,utils}/`、`configs/`、`scripts/`、`start_viz.bat`、`docs/0*.md` | — | 严格遵守 `brief.md:16`（注：`scripts/viz_pipeline.py:33` 终端提示仍含“按 / 打开速搜”，属范围外遗留文案，暂不修改） |

### 9.2 前后端并行开发契约边界

- **后端交付即独立可测**：GPT 仅凭 §2–§6 与 §8 即可完整实现 `v3_catalog.py`、`v3_progress.py`、`v3_tracer.py`、`server.py` 与 `tests/test_viz_v3.py`，无需等待前端文件。
- **前端交付即独立可开发**：Gemini 依据 §3 的静态 JSON Schema 与 §7 的视图契约编写全部 `web/` 模块，并按 Claude 视觉规范填充 `css/tokens.css` 与 `layout/components.css`，无需等待后端合并即可用 mock JSON 校验 12 种视图与 960px 布局。
- **静态文件清单对齐约定**：`server.py` 的 `_STATIC_FILES` 必须与 §9.1 所列 `src/viz/web/` 全部 24 个静态文件的相对路径（以 `/` 开头）完全一致，任何增删须同步更新本表与 `_STATIC_FILES`。

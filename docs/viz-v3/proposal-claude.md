# 教学台 V3 · 独立方案（Claude）

> 输入：`brief.md`。本方案的核心主张只有一句：**骨架（slot）与内容（binding）分离**——主轴的 9 个槽位全站固定，阶段只决定每个槽位里装什么。前后端、测试、文案预算都围绕这一点组织。

---

## 1. 信息架构

### 1.1 主轴槽位（全阶段共享，固定 9 个 + 1 个回环）

| slot id | 短名（主轴显示） | 区域 | 说明 |
| :-- | :-- | :-- | :-- |
| `raw` | 原始数据 | prep（只做一次） | 磁盘上的文件 / 帧 |
| `dataset` | Dataset | prep | `__len__` + `__getitem__`，按下标取 1 个样本 |
| `transform` | 预处理 | prep | 在 `__getitem__` 内对单样本执行；PIL/uint8 → float 张量 |
| `batch` | 批次 | loop | DataLoader 把 B 个样本堆成一个批次 |
| `forward` | 前向 | loop | `model(images)` |
| `logits` | logits | loop | 每个样本 K 个类别的原始得分 |
| `loss` | loss | loop | 标量；与 labels 比较 |
| `backward` | 反向 | loop | `zero_grad()` 清零 → `loss.backward()` 写入 `.grad` |
| `step` | 更新 | loop | `optimizer.step()` 用 `.grad` 改参数 |
| `evaluate` | 验证 | eval 支线 | 从 `forward` 分出的灰色支线：`model.eval()` + `inference_mode()`，只前向 + 统计准确率 |

- 回环（不是节点）：从 `step` 回到 `batch` 的弧线，标注 `× N batch`（Lab02：⌈6000/64⌉ = 94）与 `× E epoch`（Lab02：5）。
- eval 支线画在主轴下方，起点在 `forward`、终点是 `evaluate` 节点，与训练链视觉上共享前向、分叉在“之后要不要反传”这一点——这正是训练 / 验证唯一的本质差别。
- `zero_grad` 放进 `backward` 槽而不是单独成节点：对初学者而言“清零 → 反传”是一个动作的两半；第 ⑥ 层专门讲“梯度会累加”的坑。

### 1.2 阶段 binding（每个 slot 在每个阶段映射到什么）

| slot | Lab 02（真实） | Lab 03（示意） | V1 训练（示意） |
| :-- | :-- | :-- | :-- |
| raw | Fashion-MNIST idx 文件，`uint8 (28,28)` | CIFAR-10 `uint8 (32,32,3)` | 切片 PNG `uint8 (64,64,3)` |
| dataset | `datasets.FashionMNIST` + `Subset` → 进度 `fashion_dataset` | `datasets.CIFAR10` → `cifar_transforms` | `MuseDashWindowDataset` → `musedash_dataset`（+ 辅助：`class_weights`，挂在 loss 槽第 ④ 层） |
| transform | `ToTensor` + `Normalize((0.5,),(0.5,))` → 同 `fashion_dataset` | 同上 `cifar_transforms` | `build_train/eval_transform` → `v1_transforms` |
| batch | `DataLoader(bs=64, shuffle=True)` → `dataloader_batch` | `(B,3,32,32)` | `(B,3,64,64)` |
| forward | `SimpleMLP`（Flatten→784→256→10）→ `simple_mlp` | `conv_stage1` / `conv_stage2_3` / `adaptive_avg_pool` / `linear_head`（4 个进度点并入一个槽，第 ③ 层画特征图逐级缩小的条带） | `SimpleMuseDashCNN` → `simple_musedash_cnn` |
| logits | `(64,10)` → `simple_mlp` | `(B,10)` → `linear_head` | `(B,4)` → `simple_musedash_cnn` |
| loss | `CrossEntropyLoss` → `cross_entropy` | 无学习者代码 → 状态“复用 Lab 02” | 带 `class_weights` 的 CE → `class_weights` |
| backward | `train_one_epoch` → `train_loop` | 复用 Lab 02（灰） | `train_one_epoch` → `trainer_amp_loop` |
| step | `AdamW(lr=1e-3)` → `train_loop` | 复用 Lab 02（灰） | 同上 `trainer_amp_loop` |
| evaluate | `evaluate` → `eval_loop` | 复用 Lab 02（灰） | `evaluate_one_epoch` → `checkpoint_eval` |

- 一个 slot 可以映射多个进度节点（Lab03 forward），一个进度节点也可以被多个 slot 引用（`train_loop` 同时驱动 backward / step）。slot 状态 = 所映射进度节点的合成（全完成=完成；任一进行中或部分完成=进行中；否则未开始；仓库提供=灰）。
- “复用 Lab 02”的槽位不是空槽：仍显示该阶段对应形状（如 Lab03 的 `(B,10)` logits 进 CE），第 ⑤ 层写“本阶段没有新代码，循环与 Lab 02 完全相同”——这句话本身就在强化“骨架不变”。

### 1.3 两个胶囊（子轴）

- 左「前置原理 · Lab 01」：两条短子轴，互不相连
  - 张量布局：`raw_nhwc_tensor`（NHWC uint8）→ `preprocess_batch`（NCHW float）
  - autograd 闭环：`linear_forward` → `mse_loss` → `autograd_backward` → `sgd_step`（回环）
  - 每个子节点同样用 6 层详情；第 ③ 层复用现有 probe（`lab01_preprocess` / `lab01_autograd`）。
- 右「训练之后 · 实机推理」：`window_capture` → `roi_crop` → `window_perception` → `v1_rule_controller`（→ `input_driver`），全部“仓库提供”灰点；第 ③ 层复用 `v1_live_perception` / `v1_live_controller` probe。
- 胶囊展开时**替换**主轴区域（主轴折叠成一行面包屑“← 回到训练主轴”），不与主轴同屏并列——遵守“同屏一个主角”。

### 1.4 默认定位（**需裁决，见 §6-R1**）

默认选中 = 当前阶段内，按主轴顺序**第一个未完成**的 slot。按目前扫描结果，Lab 02 是 `forward`（`simple_mlp` 进行中），而不是共识里写的 `train_loop`（backward）。

---

## 2. 后端数据契约

### 2.1 端点

| 方法 | 路径 | 用途 | 频率 |
| :-- | :-- | :-- | :-- |
| GET | `/api/course` | 骨架 + 全部阶段 binding + 6 层文案（静态，启动后不变） | 页面加载 1 次 |
| GET | `/api/progress` | AST 扫描 → slot 状态 + 推荐 slot | 加载 + 点“同步”+ 窗口重新获得焦点时 |
| POST | `/api/trace` | 追踪一个样本，**一次返回全部 slot** 的张量摘要 | 用户选样本时 |
| GET | `/api/source?file=&symbol=` | 源码片段（保留现有白名单） | 展开第 ⑤ 层时 |
| POST | `/api/probe` | 保留，仅服务两个胶囊 | 打开胶囊子节点时 |

拆分 course / progress 的理由：文案大且不变，进度小且常变；“同步进度”只需重拉几百字节。

### 2.2 `/api/course`

```jsonc
{
  "schema_version": 3,
  "dim_roles": {            // 全站维度色语义的唯一来源；前端按 role 着色
    "batch":   {"symbol": "B", "label": "批次"},
    "channel": {"symbol": "C", "label": "通道"},
    "height":  {"symbol": "H", "label": "高"},
    "width":   {"symbol": "W", "label": "宽"},
    "feature": {"symbol": "D", "label": "特征"},
    "class":   {"symbol": "K", "label": "类别"}
  },
  "slots": [ {"id": "raw", "short": "原始数据", "icon": "file", "zone": "prep"} ],   // 10 个，顺序即主轴顺序
  "loop": {"from": "step", "to": "batch"},
  "eval_branch": {"from": "forward", "to": "evaluate"},
  "stages": [
    {
      "id": "lab02", "label": "Lab 02", "data_mode": "real",   // real | synthetic
      "loop_counts": {"batches": 94, "epochs": 5},
      "bindings": { "<slot_id>": Binding }
    }
  ],
  "capsules": [ {"id": "lab01", "side": "left", "label": "前置原理 · Lab 01", "tracks": [ {"title": "张量布局", "nodes": [Binding]} ]} ]
}
```

`Binding`（一个 slot 在一个阶段的内容；6 层一一对应）：

```jsonc
{
  "progress_ids": ["simple_mlp"],          // 进度节点映射（可多个，可为空=仓库提供/复用）
  "reuse_note": null,                       // 非空时该槽为“复用 Lab 02”灰态，值是一句说明
  "L1_what": "把一批图片交给模型，得到每张图 10 个类别的原始得分。",   // ≤ 40 字
  "L2_shape": {
    "in":  {"label": "图像批次", "dims": [[64,"batch"],[1,"channel"],[28,"height"],[28,"width"]], "dtype": "float32"},
    "out": {"label": "logits",   "dims": [[64,"batch"],[10,"class"]], "dtype": "float32"},
    "note": "Flatten 把 1×28×28 摊成 784，再由两层 Linear 压到 10。"       // ≤ 40 字
  },
  "L3_view": {"kind": "image|stack|vector|bars|scalar|heatmap|grad_bars|param_delta|fmap_strip|split", "trace_key": "forward"},
  "L4_api": [ {"sig": "nn.Linear(in_features, out_features)", "params": [["in_features","输入特征数，这里 784"]], "line": "nn.Linear(28 * 28, hidden_dim)"} ],   // ≤ 3 条
  "L5_code": {"file": "labs/02_mlp_mnist_pipeline.ipynb", "symbol": "SimpleMLP", "todo_hint": "在 __init__ 里搭 nn.Sequential"},
  "L6_tips": {"pitfall": "...", "cpp": "..."}                                 // 各 ≤ 60 字
}
```

- `dims` 用 `[size, role]` 对，前端据此给形状文字逐数字着色，标尺颜色也取同一 role——维度色语义在契约层就固定，不靠前端猜。
- 文案长度上限写进测试（§5），**防拥挤从数据源头卡住**，而不是靠前端截断。

### 2.3 `/api/progress`

```jsonc
{
  "slot_status": {"lab02": {"forward": "in_progress", "backward": "upcoming"}},  // completed|in_progress|upcoming|ready|reuse
  "capsule_status": {"lab01": "completed", "live": "ready"},
  "recommended": {"stage": "lab02", "slot": "forward"},
  "stage_summary": {"lab02": {"done": 3, "total": 6}},
  "scanned_at": "ISO-8601"
}
```

由现有 `scan_progress()` 结果 + §1.2 映射表合成；`scanner.py` 本身不改（28 个进度节点 ID 原样保留）。

### 2.4 `/api/trace`

请求：

```json
{"stage": "lab02", "pick": {"by": "class", "value": 0}, "seed": 42}
```

`pick.by ∈ {"class","index","random"}`；`class` = 该类别在 6000 子集中的第一张；`random` 用 `seed`。

响应：

```jsonc
{
  "stage": "lab02", "data_mode": "real", "seed": 42,
  "sample": {"index": 1, "label": 0, "label_name": "T 恤/上衣"},
  "model_state": "random_init",                // 本期只做随机初始化（理由见 R3）
  "steps": {
    "raw":       {"impl": "repo", "tensors": [T]},
    "transform": {"impl": "repo", "tensors": [T_before, T_after]},
    "batch":     {"impl": "learner", "tensors": [T], "companions": [[784 uint8], "... 7 张"], "selected_pos": 13},
    "forward":   {"impl": "reference", "fallback_reason": "你的 SimpleMLP 尚未完成（forward 抛出 NotImplementedError）", "tensors": [T_flat, T_hidden]},
    "logits":    {"impl": "reference", "tensors": [T], "probs": [10 floats], "pred": 3},
    "loss":      {"impl": "learner", "tensors": [T_scalar], "per_sample": 2.41, "ln_k": 2.303},
    "backward":  {"impl": "reference", "grad_norms": [["net.1.weight", 0.83], ["net.1.bias", 0.05], ["net.4.weight", 0.41], ["net.4.bias", 0.02]], "first_layer_grad": T_heat},
    "step":      {"impl": "reference", "param_delta_norm": 0.0041, "loss_before": 2.33, "loss_after": 2.27},
    "evaluate":  {"impl": "reference", "batch_acc": 0.09, "note": "未训练模型 ≈ 随机猜（1/10）"}
  },
  "elapsed_ms": 180
}
```

张量摘要 `T`：

```jsonc
{"name": "images[13]", "dims": [[1,"channel"],[28,"height"],[28,"width"]], "dtype": "float32",
 "stats": {"min": -1.0, "max": 1.0, "mean": -0.43},
 "data": [784 个数，四舍五入到 3 位], "encoding": "row_major"}
```

- **传数值矩阵而不是 PNG**：前端用 Canvas 自绘，才能做“悬停看像素值”“标尺 + 维度色”“同一张图归一化前后用同一色标对比”。28×28 = 784 个数，量很小。
- 大张量不传全量：`(64,1,28,28)` 只传选中样本 + 7 张陪跑缩略图（叠放卡片后 56 张只画边框），`(784,256)` 权重梯度只传第一层对选中样本最敏感的 1 个隐藏单元对应的 784 维切片，reshape 成 28×28 热力图（第 ⑥ 层解释“这是第 37 号隐藏神经元看这张图哪里”）。

---

## 3. 追踪计算流程

1. **数据**：复用 `prober._fashion_samples()` 直接读 idx 文件（不依赖 torchvision 下载）；路径 = `<root>/labs/_lab_data/FashionMNIST/raw`。找不到 → 整个阶段降级为 `synthetic`，顶栏写“未找到本地 Fashion-MNIST，当前为示意数据”。
2. **构造批次**：`torch.Generator().manual_seed(seed)` 从 6000 子集抽 63 张 + 选中样本，选中样本插在随机位置 `selected_pos`（让“它只是批次里的一员”可见）。
3. **逐 slot 选实现**：每个 slot 先看进度状态——`completed` 才尝试学习者实现（复用 `prober._load_definition` 从 notebook 抽 `SimpleMLP` / `train_one_epoch` 定义执行）；未完成或执行抛异常 → 用 `solutions/` 参考实现，`impl="reference"` 并写 `fallback_reason`（异常时附一行异常摘要）。**slot 之间独立降级**：你的 Dataset 写好了，就用你的数据进参考模型。
4. **反向与更新**：在**副本**模型上执行一次 `zero_grad → forward → loss → backward → step`，记录梯度范数与参数变化，再用同一批次前向一次得到 `loss_after`。原模型不动，保证重复请求结果一致。
5. **随机性**：`torch.manual_seed(seed)` 固定模型初始化；`model.eval()` 下取 forward/logits（避免 Dropout 让同一请求两次结果不同），训练步骤用 `model.train()` 并在 L6 说明 Dropout 带来的差异。
6. **合成数据（Lab03 / V1）**：用 `seed` 生成有结构的合成图（Lab03：彩色几何块；V1：复用 `prober._game_frame` 的轨道画面切片），同样走参考模型，全部 `impl="synthetic"`；前端在第 ③ 层角标“示意”。
7. **性能**：CPU 单次追踪目标 < 500 ms（MLP 前反向 + 小 CNN 前向都在几十毫秒量级，主要耗时是首次读 idx 文件 → 进程内缓存）。同一 `(stage, pick, seed, 进度指纹)` 结果缓存，进度变化后失效。
8. **安全**：沿用 `_PROBE_LOCK` 串行执行；执行学习者代码已是现状（本机、本人代码），保持 127.0.0.1 限制；请求体 ≤ 16KB、字段白名单校验。

---

## 4. 前端结构（视觉另出规范）

```
web/
  index.html          三块骨架：#topbar / #axis / #detail
  app.js              入口：拉 course + progress，初始化 store，订阅渲染
  store.js            唯一状态：{stage, slot, capsule, trace, progress, openLayers}
  api.js              fetch 封装 + 错误归一
  axis.js             SVG 主轴：槽位、回环弧、eval 支线、状态点、推荐呼吸
  detail.js           6 层容器；①②③ 展开，④⑤⑥ 折叠；“展开更多”
  shape.js            dims → 逐数字着色的形状文字 + 前后对比箭头
  views/              第 ③ 层可视化，每个 kind 一个模块
    image.js            Canvas 灰度/RGB 图 + H/W 标尺 + C 标注 + 悬停像素值
    stack.js            叠放卡片批次，选中样本高亮
    vector.js           784 维展平条（28 段分隔，可悬停回映到原图位置）
    bars.js             logits / 概率柱，真值类与预测类标注
    scalar.js           loss 数值 + ln(K) 参考线
    grad_bars.js        各层梯度范数 + 第一层梯度热力图
    param_delta.js      更新前后差值
    fmap_strip.js       特征图逐级缩小条带（Lab03 / V1）
  tokens.css          颜色/字号/间距 token；dim-role 色；深浅色
  layout.css / components.css
```

- 渲染流程：`store.set()` → 只重绘受影响区（切 slot 只重绘 detail；切 stage 重绘 axis 状态 + detail；trace 到达只重绘第 ③ 层）。
- 键盘：←/→ 切 slot，Enter 展开折叠层，`T` 进入追踪“下一步”。
- 追踪模式不是新页面：选中样本后，主轴上出现一枚“样本标记”停在当前 slot，详情区第 ③ 层切换为该样本的真实张量；“下一步”= 选中下一个 slot。

---

## 5. 测试计划（`tests/test_viz.py` 重写）

1. **契约完整性**：10 个 slot × 3 阶段 binding 全覆盖；`progress_ids` 全部存在于 `scan_progress()` 输出；`dims.role` ∈ `dim_roles`；`L3_view.kind` ∈ 前端支持集合。
2. **文案预算（防拥挤的机器检查）**：`L1_what` ≤ 40 字、`L2_shape.note` ≤ 40、`L6` 各 ≤ 60、`L4_api` ≤ 3 条；单 binding ①②③ 层合计 ≤ 300 字。
3. **追踪数值**：Lab02 `pick=class 0, seed 42` 两次请求逐字段相等；`transform` 后 min/max ∈ [-1,1]；`batch` 形状 `(64,1,28,28)`；`logits` 形状 `(64,10)`、probs 和为 1；随机初始化 `loss` ∈ [1.8, 2.8]（≈ ln10）；`step` 后 `param_delta_norm > 0` 且 `evaluate` 前后参数不变。
4. **降级逻辑**：临时工作区内放未完成 notebook → 对应 slot `impl="reference"` 且有 `fallback_reason`；放完成版 → `impl="learner"`；学习者代码抛异常 → 降级不崩；删掉数据目录 → `data_mode="synthetic"`。
5. **安全边界**：保留现有 Host 校验、源码穿越、请求体超限、非法 JSON、未知字段测试。
6. **性能**：追踪单次 < 1.5 s（CI 宽松阈值）。

---

## 6. 风险与异议（请审计方 / 总负责人裁决）

- **R1 默认定位与共识不符**：共识写“自动定位到 `train_loop`”，但扫描显示学习者当前最靠前的未完成点是 `simple_mlp`（进行中）。我建议规则化为“第一个未完成 slot”，而不是写死 `train_loop`——需向用户确认。
- **R2 胶囊替换主轴**：§1.3 让胶囊展开时替换主轴而非并列，这是对共识“可折叠胶囊”的具体化，若审计方认为会让用户迷失位置，可改为主轴上方插入一行子轴。
- **R3 只做随机初始化模型**：追踪的 logits 接近均匀、loss≈ln10，这本身是好的教学点（“没学过的模型就是瞎猜”），但学习者可能想看“训练后”对比。预训练 1 epoch 需 CPU ~3–5 s 且要缓存，本期不做，列为后续。
- **R4 学习者代码执行稳定性**：notebook 中学习者定义可能依赖前面单元的变量；`_load_definition` 只抽类/函数定义，不跑顶层代码。若定义引用了全局变量，按异常降级处理并在 `fallback_reason` 原样提示。
- **R5 Lab03 的训练相关槽全是“复用”**：Lab03 阶段有 4 个灰槽，可能显得空。我认为这恰好是“骨架不变”的证据；若审计方认为观感太空，可让 Lab03 只高亮 forward 并淡化其余。
- **R6 960px 下 10 个节点**：每节点约 80px，短名必须 ≤ 4 个汉字或等宽 8 字符，已在 slot 短名中满足；eval 支线放主轴下方，不占横向宽度。

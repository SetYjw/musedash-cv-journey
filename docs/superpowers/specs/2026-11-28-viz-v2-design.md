# Muse Dash CV Journey · 教学可视化平台 V2 设计与前后端数据契约

> 本文档是 V2 重构的前后端唯一契约，由 Antigravity（前端与体验架构）与 Codex `gpt-6.2-sol` High（后端数据引擎与契约测试）共同遵循。

## 1. 产品目标与核心原则

1. **低认知负荷（防一屏拥挤）**：每个学习阶段严格拆分为三个聚焦子视图——`① 阶段导览`、`② 训练 / 数据管线`、`③ 重点数据结构图鉴`；同屏只专注一件事。
2. **流程与数据结构双向结合**：
   - 在 `② 训练 / 数据管线` 中，步骤节点与流转数据胶囊视觉分层，显式呈现 **Epoch 外层循环 / Batch 内层迭代** 与 **训练分支 vs 验证分支**，且彻底拆分 Lab 01 的两个独立任务（图像预处理 vs 手写回归闭环）。
   - 点击管线中任意步骤或数据胶囊，可直接跳转至 `③ 重点数据结构图鉴` 对应条目；在图鉴中点击“产出步骤 / 消费步骤”也可跳回管线高亮对应节点。
3. **维度语义透明化**：每个重点数据结构必须清晰呈现：
   - **逐轴语义拆解卡**（Axis 编号、符号 `B/C/H/W` 或逻辑字段名、示例大小、白话含义、示例说明、角色色标）
   - **数据类型 `dtype` 与数值区间 `value_range`**
   - **前后维度变换对比**（上游形状 → 当前形状 → 下游形状 + 变化原因）
   - **索引切片直觉表**（3–4 条真实 Python 索引/切片表达式、结果形状、大白话含义）
4. **保留轻量底座与按需深入**：保留 `start_viz.bat`、`scripts/viz_pipeline.py`、`src/viz/scanner.py`（实时 AST 进度扫描）与 `src/viz/prober.py`（12 个 CPU 实时张量试跑探针），源码查看、避坑提示/C++ 类比、CPU 实时试跑全部作为按需展开区存在。

---

## 2. 后端 API 契约（`src/viz/server.py`）

保持所有既有安全边界（仅监听 `127.0.0.1`、Host 校验、`/api/source` 白名单目录防穿越、`/api/probe` JSON 与模式校验）。

### `GET /api/state` 响应体（`schema_version: 2`）

```json
{
  "schema_version": 2,
  "stages": [Stage],
  "pipelines": [Pipeline],
  "nodes": [Node],
  "edges": [Edge],
  "structures": [DataStructure],
  "progress": ProgressSnapshot,
  "recommended_stage_id": "stage2_lab02",
  "generated_at": "ISO-8601 UTC"
}
```

> 说明：保留顶层 `stages`、`nodes`、`edges`、`progress`、`recommended_stage_id`、`generated_at` 字段兼容既有能力，并新增 `schema_version`、`pipelines`、`structures` 作为 V2 一等实体。

---

## 3. 核心数据结构 Schema（`src/viz/catalog.py`）

### 3.1 `Stage`（共 5 个阶段，ID 保持不变）

Stage IDs（按 `order` 1..5 排列）：
- `stage1_lab01`
- `stage2_lab02`
- `stage3_lab03`
- `stage4_v1_train`
- `stage5_v1_live`

```python
{
    "id": str,
    "order": int,
    "title": str,
    "short_title": str,
    "subtitle": str,
    "goal": str,
    "files": list[str],
    "overview": {
        "summary": str,              # 1-2 句白话：这一阶段到底在解决什么问题
        "storyline": list[str],      # 3-4 条极简学习主线步骤
        "key_takeaways": list[str],  # 2-3 条学完后应该建立的核心直觉
        "next_action": str,          # 建议初学者下一步做什么
    },
    "pipeline_ids": list[str],       # stage1_lab01 有 2 条独立子管线；其余阶段各 1 条
    "structure_ids": list[str],      # 该阶段重点数据结构 ID 列表（每阶段 4-6 个）
}
```

### 3.2 `Pipeline`（共 6 条管线）

- `stage1_lab01`:
  1. `lab01_preprocess_pipe`（任务 A · 图像张量布局预处理）
  2. `lab01_autograd_pipe`（任务 B · 手写线性回归与梯度下降闭环）
- `stage2_lab02`:
  3. `lab02_mlp_pipe`（Fashion-MNIST 训练与验证闭环）
- `stage3_lab03`:
  4. `lab03_cnn_pipe`（CIFAR-10 卷积特征提取与空间缩放）
- `stage4_v1_train`:
  5. `v1_train_pipe`（Muse Dash V1 端到端训练与验证管线）
- `stage5_v1_live`:
  6. `v1_live_pipe`（本地 4080 每帧采集、推理与规则控制闭环）

```python
{
    "id": str,
    "stage_id": str,
    "title": str,
    "subtitle": str,
    "loop_context": {                # 若无循环可为 None（如 lab01_preprocess_pipe / lab03_cnn_pipe）
        "outer_label": str,          # 如 "Epoch 外层循环（遍历完整数据集）"
        "inner_label": str,          # 如 "Batch 内层迭代（每次 64 张图）"
        "cycle_note": str,           # 1 句话解释循环如何周而复始
    } | None,
    "lanes": [
        {
            "id": str,
            "role": "setup" | "main" | "auxiliary" | "train" | "eval",
            "title": str,            # 如 "准备数据与拼批"、"训练分支 · model.train()"、"验证分支 · model.eval()"
            "badge": str,            # 短标签，如 "数据入口" / "前向主链" / "并行支路" / "反向更新" / "只读评估"
            "description": str,      # 1 句白话说明本轨道职责
            "is_loop_body": bool,    # 是否位于 Epoch/Batch 循环框内部
            "step_ids": list[str],   # 按执行顺序排列的 node id（每条 lane 至少 1 个节点）
        }
    ],
    "edges": [
        {
            "id": str,               # f"{source}__{target}" 或带后缀保证唯一
            "pipeline_id": str,
            "stage_id": str,
            "source": str,           # node id
            "target": str,           # node id
            "label": str,            # 简短中文动作/数据名
            "shape_hint": str,       # 传递的数据形状简写
            "structure_id": str | None,  # 关联的数据结构 ID，用于一键跳转图鉴
            "kind": "flow" | "branch" | "merge" | "loop_back",
        }
    ],
}
```

> 关键约束：
> - **Lab 01** 的 `lab01_preprocess_pipe` 包含 `raw_nhwc_tensor -> preprocess_batch`；`lab01_autograd_pipe` 包含 `linear_forward -> mse_loss -> autograd_backward -> sgd_step`（并可带 `loop_back` 边 `sgd_step -> linear_forward` 体现迭代闭环）。**两条管线之间不再有虚假硬连边！**
> - **Lab 02** 必须把 `train_eval_loop` 清晰接入训练/验证闭环：建议 `lanes` 分为：
>   - `setup`（`fashion_dataset`, `dataloader_batch`）
>   - `main`（`simple_mlp`, `cross_entropy`，`is_loop_body=True`）
>   - `train`（`train_eval_loop` 或新增不破坏既有进度节点的清晰展示？注意：**所有 27 个既有节点 ID 必须原样保留**，以便 `scanner.py` 无缝匹配！可以在 `lab02_mlp_pipe` 中通过清晰 `lanes` + `edges` 显式区分训练/验证两条路径，或在 `stage2_lab02` / `stage4_v1_train` 中让 `train_eval_loop` / `trainer_amp_loop`（训练分支）与 `checkpoint_eval`（验证分支）各自成轨；针对 Lab 02 甚至可考虑是否把 `train_one_epoch` 与 `evaluate` 拆成 2 个展示节点或在 `scanner.py` 同步支持 `lab02_train_step` + `lab02_eval_step`——**更干净的做法**：如果我们在 Lab 02 把训练与验证显式呈现为两条并行分支，请保留既有 27 个节点 ID，或者若为 Lab 02 拆出独立 `eval_loop` 节点，必须同步更新 `scanner.py` 与 `tests/test_viz.py`！推荐：**Lab 02 拆成 `train_loop`（对应 `train_one_epoch`）与 `eval_loop`（对应 `evaluate`），或在保留 `train_eval_loop` 作为 `train` 分支的同时新增 `eval_validation` 节点对应 `evaluate`（且 `scanner.py` 分别精确扫描 `train_one_epoch` 与 `evaluate`！）** —— 这样 Lab 02 和 V1 训练一样，都能在视觉上把 **训练分支（model.train + backward + step）** 与 **验证分支（model.eval + inference_mode）** 真正画成清晰的两条轨道！）
> - 让我们锁定这一点：**Lab 02 拆分为 `train_loop`（扫描 `train_one_epoch`）与 `eval_loop`（扫描 `evaluate`）**，共 28 个节点！这样初学者在 Lab 02 就能清清楚楚看见“训练闭环”和“验证分支”的并排对比！
> - **V1 训练（`v1_train_pipe`）** 4 条清晰轨道：
>   - `setup`（数据入口）：`musedash_dataset` → `v1_transforms`
>   - `auxiliary`（并行支路）：`class_weights`（从 `musedash_dataset` 的 `class_counts` 分出，汇入训练/损失）
>   - `train`（训练分支 · `is_loop_body=True`）：`simple_musedash_cnn` → `trainer_amp_loop`（带 `loop_back` 回到下一 Batch）
>   - `eval`（验证与保存分支 · `is_loop_body=True`）：`checkpoint_eval`（`model.eval()` + `inference_mode()`，算 Macro-F1、混淆矩阵、保存 `best.pth`）

### 3.3 `Node`（共 28 个节点，保留所有既有功能字段 + V2 精简字段）

```python
{
    # 既有兼容字段
    "id": str,
    "stage_id": str,
    "title": str,
    "kind": "data" | "object" | "function" | "module",
    "subtitle": str,
    "badge_shape": str,
    "source_ref": {"file": str, "symbol": str},
    "probe_id": str | None,
    "progress_target": {"type": str, "file": str, "check": str},
    "cards": {
        "io": {"input_type": str, "input_shape": str, "output_type": str, "output_shape": str},
        "anatomy": {"what_is_it": str, "cpp_analogy": str, "holds": list[str], "called_by": str, "calls": list[str]},
        "why": {"purpose": str, "if_omitted": str},
    },
    # V2 新增聚焦字段
    "pipeline_id": str,
    "lane_id": str,
    "plain_summary": str,            # 1-2 句极简白话说明“这一步干嘛”
    "shape_transform": {
        "before_label": str,         # 如 "原始 RGB 切片批次"
        "before_shape": str,         # 如 "(2, 96, 96, 3) uint8"
        "after_label": str,          # 如 "PyTorch 标准 NCHW 浮点张量"
        "after_shape": str,          # 如 "(2, 3, 96, 96) float32"
        "changed_note": str,         # 白话解释哪一维变了、为什么变
    },
    "structure_ids": list[str],      # 本步直接涉及的重点数据结构 ID（1-3 个）
    "key_calls": list[str],          # 本步最核心的 2-4 个 PyTorch API/动作
}
```

### 3.4 `DataStructure`（`structures`，每阶段 4–6 个，共 24–28 个）

```python
{
    "id": str,
    "stage_id": str,
    "name": str,                     # 中文易懂名称，如 "DataLoader 图像批次"
    "code_name": str,                # 代码变量/类名，如 "images: torch.Tensor"
    "category": "dataset" | "tensor" | "scalar" | "object",
    "summary": str,                  # 一句话讲清它在内存里装了什么、在训练里起什么作用
    "shape_display": str,            # 如 "(64, 1, 28, 28)" 或 "len=50000，单样本 (1, 28, 28) + int"
    "dtype": str,                    # 如 "torch.float32" / "torch.uint8" / "Dataset 容器"
    "value_range": str,              # 如 "[-1.0, 1.0]（均值 0 附近）" / "整数 0~9"
    "axes": [                        # 至少 1 项；张量按物理轴拆解，Dataset/对象按层级/核心字段拆解
        {
            "axis": str,             # 如 "轴 0" / "轴 1" / "样本维" / "字段 1"
            "symbol": str,           # 如 "B" / "C" / "H" / "W" / "N" / "K" / "Item"
            "size": str,             # 如 "64" / "1" / "28" / "50000" / "4"
            "meaning": str,          # 白话解释这一维/字段的业务含义
            "example": str,          # 一句具体举例
            "color_role": "batch" | "channel" | "height" | "width" | "feature" | "class" | "field",
        }
    ],
    "evolution": {
        "from_label": str,           # 上游来源名称
        "from_shape": str,           # 上游形状
        "current_shape": str,        # 当前形状
        "to_label": str,             # 下游去向名称
        "to_shape": str,             # 下游形状
        "why_changed": str,          # 为什么发生这种形态/维度演变
    },
    "slices": [                      # 2-4 条真实 Python 索引/访问示例
        {
            "expr": str,             # 如 "images[0, 0, 14, 14]"
            "result_shape": str,     # 如 "标量 float32"
            "meaning": str,          # 如 "第 1 张图中心像素 (14, 14) 的标准化亮度值"
        }
    ],
    "flow_links": {
        "produced_by": list[str],    # 产出它的 node id 列表（至少 1 个，除非外部原始输入）
        "consumed_by": list[str],    # 消费它的 node id 列表（可为空若是最终输出）
    },
    "probe_id": str | None,          # 可选，关联可直接试跑查看真实数值的 probe_id
    "extra_note": str,               # 可选，避坑提醒或内存直觉补充（前端默认折叠）
}
```

### 3.5 各阶段重点数据结构清单（必含项）

- **Stage 1 · Lab 01（4 个）**：
  1. `s_lab01_raw_batch`：原始截屏 RGB 像素批次 `raw_batch (2, 96, 96, 3) uint8`
  2. `s_lab01_nchw_batch`：预处理后的 NCHW 浮点批次 `x_nchw (2, 3, 96, 96) float32`
  3. `s_lab01_reg_samples`：回归样本与真值 `x_data / y_true (128, 1) float32`（重点说明 `(128, 1)` vs `(128,)` 广播陷阱）
  4. `s_lab01_params_grad`：可训练参数与梯度缓冲 `w (1, 1), b (1,) & .grad`
- **Stage 2 · Lab 02（5 个）**：
  1. `s_lab02_dataset`：Fashion-MNIST 训练集与验证集 `train_ds / val_ds (Subset)`
  2. `s_lab02_images_batch`：DataLoader 图像批次 `images (64, 1, 28, 28) float32`
  3. `s_lab02_labels_batch`：DataLoader 标签批次 `labels (64,) int64`
  4. `s_lab02_mlp_logits`：MLP 原始类别得分 `logits (64, 10) float32`
  5. `s_lab02_ce_loss`：交叉熵标量损失 `loss () float32`
- **Stage 3 · Lab 03（5 个）**：
  1. `s_lab03_cifar_batch`：CIFAR-10 RGB 图像批次 `images (B, 3, 32, 32) float32`
  2. `s_lab03_stage1_fmap`：Stage 1 浅层特征图 `fmap (B, 32, 16, 16)`
  3. `s_lab03_stage3_fmap`：Stage 3 深层特征图 `feat (B, 128, 4, 4)`
  4. `s_lab03_pooled`：全局平均池化输出 `pooled (B, 128, 1, 1)`
  5. `s_lab03_logits`：10 分类原始得分 `logits (B, 10)`
- **Stage 4 · V1 训练（6 个）**：
  1. `s_v1_dataset`：Muse Dash 切片数据集 `MuseDashWindowDataset`（4 类固定目录映射 + 懒加载 `samples`）
  2. `s_v1_slice_tensor`：单张增强/预处理切片 `img (3, 64, 64) float32`
  3. `s_v1_train_batch`：V1 训练批次 `images (B, 3, 64, 64) + targets (B,)`
  4. `s_v1_class_weights`：平滑反频率类别权重 `class_weights (4,) float32`
  5. `s_v1_cnn_features`：四级卷积特征图 `feat (B, 256, 4, 4)`（清晰说明 64→32→16→8→4 四次池化）
  6. `s_v1_logits_and_metrics`：四分类得分与验证报告 `logits (B, 4) → val_macro_f1 & 4×4 混淆矩阵`
- **Stage 5 · V1 实机（4 个）**：
  1. `s_live_frame_bgr`：整帧游戏画面 `frame_bgr (720, 1280, 3) uint8 BGR`
  2. `s_live_roi_batch`：上下轨合并推理批次 `roi_batch (2, 3, 64, 64) float32`
  3. `s_live_perception`：双轨感知结果对象 `PerceptionResult (upper / lower LanePrediction)`
  4. `s_live_key_actions`：单帧控制指令集合 `KeyActions (tap / press / release)`

---

## 4. 前后端分工与验收清单

- **Codex `gpt-6.2-sol` (High)**：
  1. 按本文档升级 `src/viz/catalog.py`（完整 5 阶段、6 管线、28 节点、24 重点数据结构，保证所有跨引用 ID 严格一致、文案通俗准确）。
  2. 适配 `src/viz/scanner.py`（Lab 02 拆分 `train_loop` 与 `eval_loop` 的精确扫描）、`src/viz/server.py`（`/api/state` 返回 `schema_version: 2`、`pipelines`、`structures` 并保持全部安全防护）、确认 `src/viz/prober.py` 12 个探针正常。
  3. 升级 `tests/test_viz.py`，完整校验 V2 契约、所有引用完整性（`pipeline_ids`、`lane.step_ids`、`edge.structure_id`、`node.structure_ids`、`structure.flow_links`、`axes`、`slices`）、`scanner` 扫描逻辑、12 个 probe 及 HTTP API 安全测试，并运行 `pytest tests/test_viz.py tests/test_smoke.py -v` 全绿。
- **Antigravity（Gemini 4 Neon）**：
  1. 全新重构 `src/viz/web/index.html`、`src/viz/web/styles.css`、`src/viz/web/app.js`，严格消费上述 V2 契约，打造低认知负荷的三视角交互界面。
  2. 本地启动服务验证前后端完整联调与交互体验。
- **独立交叉审查**：
  - Codex `gpt-6.2-sol` (High) 审查前后端完整实现与边界情况，Antigravity 修复后做最终全量验证。

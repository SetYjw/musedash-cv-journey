# 模型诊断与实机调优排错手册（DEBUG & ITERATION）

模型第一次跑起来不完美是 100% 正常的。深度学习真正的乐趣和工程含金量，在于**用数据、曲线和可视化诊断定位问题，而不是盲目乱改超参数**。

---

## 一、第一步：看懂 Loss 与指标曲线（训练诊断）

打开 W&B / SwanLab 看板（或本地 `checkpoints/v1_baseline/metrics.jsonl`），对比 `train_loss` 与 `val_loss`：

| 曲线现象 | 诊断结论 | 优先调整动作 |
| :--- | :--- | :--- |
| `train_loss` 和 `val_loss` 都很高且几乎不动（停在 `~1.38` 左右，即 $\ln 4$） | **学习率不合适或代码 Bug（欠拟合）** | ① 检查 `src/engine/trainer.py` 里有没有漏掉 `optimizer.step()` 或梯度清零写错位置；② 检查 `lr` 是否过大（试降到 `3e-4`）或过小（试升到 `1e-3`）；③ 核对标签是否全标错了 |
| `train_loss` 稳步下降，但 `val_loss` 一直在高位甚至**先降后升**，`train_acc` 99% 而 `val_acc` 75% | **典型过拟合（背下了训练集，泛化差）** | ① 扩充数据集（从 600 张加到 1200+ 张，加录 1–2 首新歌）；② 确认 `augmentations.enable: true`；③ 调高 `dropout`（如 `0.25 -> 0.4`）或 `weight_decay`（`1e-4 -> 5e-4`） |
| `train_loss` 剧烈上下震荡（锯齿状乱跳） | **学习率偏大或类别权重过于极端** | ① 将 `lr` 减半（`0.001 -> 0.0005`）；② 把 `class_weight_power` 从 `1.0` 调柔和到 `0.5` |
| `val_acc` 高达 88%，但 `val_macro_f1` 只有 0.55 | **类别不平衡陷阱**（模型偷懒大量猜 `empty`） | ① 确保 `use_class_weights: true`；② 看混淆矩阵找出召回率最低的那个少数类（通常是 `gear` 或 `hold`），针对性补录该类切片 |
| `train_loss` 和 `val_loss` 同步下降且最终平稳贴近，`val_macro_f1 >= 0.90` | **健康收敛！** | 可以下载 `best.pth` 进入本地 `--dry-run` 实机验证阶段 |

---

## 二、第二步：读懂 4 分类混淆矩阵 + 错例图片复盘

每次刷新最佳模型时，`scripts/train.py` 会自动产出两份黄金诊断物：
1. `confusion_matrix_best.png`（纵轴=真实标签 True，横轴=模型预测 Predicted，**对角线越深越好**）
2. `misclassified_best/`（把猜错的验证图片直接复制出来，文件名写成 `003_true-gear_pred-hit_conf-0.81.png`）

### 高频错例排查表

| 混淆矩阵中的典型错误 | 游戏内后果 | 根因与对策 |
| :--- | :--- | :--- |
| **`gear` 被误判为 `hit`** | AI 不但没躲齿轮，还主动按该轨一头撞上去扣血！ | 打开错例图看是不是齿轮刚露半边或被 Fever 染亮；专门补录 60–100 张齿轮样本，并检查是否有把齿轮手滑标成 `hit` 的脏标签 |
| **`hit` 被误判为 `empty`**（漏判） | 漏打音符（Miss） | 重点检查错例里是否多为 **Fever 变色帧** 或 **贴近窗边缘的音符**；补充 Fever 帧样本，调大 `ColorJitter` 亮度/色相扰动 |
| **`empty` 被误判为 `hit`**（误报） | 空挥误触、打乱节奏 | 查看错例图是不是**打击火花残影**或**背景亮斑**；把一批带打击特效的空窗专门标为 `empty` 加进训练集，并在 `v0_capture.yaml` 适当提高 `confidence_threshold`（如 `0.65 -> 0.75`） |
| **`hold` 中段被误判为 `empty`** | 长按打一半提前松手断连 | 检查训练集中 `hold` 是否只标了“长按头”而没标“中段光带”！补足长按中段切片；同时可将 `v0_capture.yaml` 中 `hold_release_grace_frames` 从 `2` 调到 `3–4` |

> **黄金迭代习惯**：永远先打开 `misclassified_best/` 亲眼看 20 张错图！你会惊讶地发现，很多时候“模型错的图”其实是你自己当初打标手滑标歪了。修干净 30 张脏标签，往往比调 10 次学习率更管用。

---

## 三、第三步：用 `--dry-run` 排查实机问题（视觉 vs 时机决策树）

千万不要刚下载 `best.pth` 就直接实机接管然后说“AI 打得不好”——你必须先分清楚到底是**“眼睛看错了（视觉模型问题）”**还是**“眼睛看对了，但手按早/按晚了（ROI 位置或控制器参数问题）”**。

先运行安全观察模式：
```powershell
python scripts/run_ai.py --capture-config configs/v0_capture.yaml --train-config configs/v1_train.yaml --checkpoint checkpoints/v1_baseline/best.pth --dry-run
```

按下面这棵决策树逐项排查：

```text
启动 --dry-run 观察小窗口
 │
 ├─[1] 右侧预览的两个 80x80 小图里根本看不到判定圈，或者画面偏移了一大截？
 │     └─> 问题在【窗口/ROI 偏移】：
 │         确认 Muse Dash 为 1280x720 窗口化且无遮挡 -> 重跑 `01_calibrate_roi.py` 保存坐标。
 │
 ├─[2] 画面对准了，但 `Inf` 推理耗时 > 15ms 或 `Loop` 耗时 > 25ms？
 │     └─> 问题在【没用上 4080 GPU 或截屏慢】：
 │         检查终端启动日志是否打印 `设备=cuda`；若显示 `cpu`，回看 `docs/00_START_HERE.md` 重装 CUDA 版 PyTorch。
 │
 ├─[3] 音符经过小图时，小窗上的预测文字经常闪错（如 hit 变 empty、gear 变 hit）？
 │     └─> 问题在【视觉模型本身】：
 │         不要硬调控制器！回到本文第二节：检查游戏内是否忘了关精灵/换了主题 -> 针对错例补数据 -> 重新上 Colab 训练。
 │
 └─[4] `--dry-run` 预测非常准且稳定，但去掉 `--dry-run` 实机打歌时判定差？
       └─> 问题在【时机 / ROI 偏移 / 控制器参数】，按下方现象精确微调：
           ├─ 总是“按晚了”（Late / Miss）：
           │   -> 把上下 ROI 的 `x` 坐标整体往【右】移动 10–25 像素（提前看到音符，补偿系统延迟）！
           ├─ 总是“按早了”（Early）：
           │   -> 把上下 ROI 的 `x` 坐标整体往【左】移动 8–15 像素，或将 `consecutive_confirm_frames` 从 `1` 改为 `2`。
           ├─ 一个普通音符触发了两次按键（双击连按误判）：
           │   -> 调大 `configs/v0_capture.yaml` 中的 `hit_cooldown_ms`（如 `110 -> 140`）。
           ├─ 连续密集双押/连打漏了第二下：
           │   -> 适当调小 `hit_cooldown_ms`（如 `110 -> 80`）。
           └─ 长按老是中途断开：
               -> 调大 `hold_release_grace_frames`（如 `2 -> 4`）。
```

---

## 四、进阶对照实验建议（学有余力时再做）

当你已经用自己手搓的 `SimpleMuseDashCNN` 跑通了 V1 实机打歌，可以做下面 3 个高价值小实验，把 CV 核心直觉彻底吃透：

1. **消融实验 1（数据增强的价值）**：把 `configs/v1_train.yaml` 中的 `augmentations.enable` 改为 `false` 训一版，对比它在 Fever 变色段的准确率掉得有多惨。
2. **消融实验 2（类别权重的价值）**：把 `use_class_weights` 改为 `false` 训一版，对比 `gear` 和 `hold` 的 Recall 变化。
3. **迁移学习对比**：把 `model.arch` 改为 `resnet18`、`pretrained: true` 训一版，对比它和 `SimpleMuseDashCNN` 在：
   - 收敛速度（第几个 Epoch 达到 0.90 Macro-F1）；
   - 验证集最高 F1；
   - RTX 4080 单帧推理耗时（可用 `src/engine/evaluator.py` 中的 `benchmark_inference_latency` 实测）。

> 当你在 4–6 级单主题歌曲上稳定跑通 V1 后，你就已经真正跨过了 PyTorch CV 入门门槛！届时如果想挑战 8–10 级高速谱、精准 Perfect 判定与跨主题泛化，就可以基于 `src/interfaces.py` 中预留的 `BasePerception` 与 `BaseController` 无缝开启 **V2（全轨道目标检测 + TTI 运动学状态机）**。

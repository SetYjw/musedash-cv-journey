"""V2 教学管线、节点解剖卡与数据结构图鉴。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

LAB01 = "labs/01_tensor_and_autograd.ipynb"
LAB02 = "labs/02_mlp_mnist_pipeline.ipynb"
LAB03 = "labs/03_cnn_cifar10_visual.ipynb"
DATASET = "src/data/dataset.py"
TRANSFORMS = "src/data/transforms.py"
MODEL = "src/models/simple_cnn.py"
TRAINER = "src/engine/trainer.py"
EVALUATOR = "src/engine/evaluator.py"
INTERFACES = "src/interfaces.py"
CONTROLLER = "src/controller/v1_rule_controller.py"

LAB1 = "stage1_lab01"
LAB2 = "stage2_lab02"
LAB3 = "stage3_lab03"
TRAIN = "stage4_v1_train"
LIVE = "stage5_v1_live"

_STAGE_ROWS = (
    (
        LAB1, "Lab 01 · 张量与反向传播", "Lab 01",
        "从 RGB 像素到一次参数更新",
        "追踪通道轴、预测值、标量损失和累加梯度。",
        [LAB01],
    ),
    (
        LAB2, "Lab 02 · DataLoader 与 MLP 闭环", "Lab 02",
        "Fashion-MNIST 灰度图像的 10 分类",
        "理解按需取样、拼批、分类损失和训练与验证模式的切换。",
        [LAB02],
    ),
    (
        LAB3, "Lab 03 · 卷积特征与池化", "Lab 03",
        "CIFAR-10 RGB 图像的三级卷积",
        "跟踪通道数和空间尺寸的变化，查看 Stage 1 的局部响应。",
        [LAB03],
    ),
    (
        TRAIN, "V1 · Muse Dash 训练管线", "V1 训练",
        "从带标签的判定窗切片到 checkpoint",
        "串联样本索引、图像增强、按类加权、CNN 前向和训练评估。",
        [DATASET, TRANSFORMS, MODEL, TRAINER, "scripts/train.py", "configs/v1_train.yaml"],
    ),
    (
        LIVE, "V1 · 本地 4080 实机打歌管线", "V1 实机",
        "从游戏帧到按键指令",
        "沿着采集、ROI、双轨预测和规则决策追踪每帧的数据。",
        [
            "src/io/screen_capture.py", INTERFACES, EVALUATOR, CONTROLLER,
            "scripts/run_ai.py", "configs/v0_capture.yaml",
        ],
    ),
)

def _node(
    node_id: str,
    title: str,
    kind: str,
    subtitle: str,
    badge_shape: str,
    file: str,
    symbol: str,
    io: tuple[str, str, str, str],
    anatomy: tuple[str, str, list[str], str, list[str]],
    why: tuple[str, str],
    probe_id: str | None = None,
) -> dict[str, Any]:
    input_type, input_shape, output_type, output_shape = io
    what, analogy, holds, called_by, calls = anatomy
    purpose, if_omitted = why
    return {
        "id": node_id,
        "title": title,
        "kind": kind,
        "subtitle": subtitle,
        "badge_shape": badge_shape,
        "source_ref": {"file": file, "symbol": symbol},
        "probe_id": probe_id,
        "cards": {
            "io": {
                "input_type": input_type,
                "input_shape": input_shape,
                "output_type": output_type,
                "output_shape": output_shape,
            },
            "anatomy": {
                "what_is_it": what,
                "cpp_analogy": analogy,
                "holds": holds,
                "called_by": called_by,
                "calls": calls,
            },
            "why": {"purpose": purpose, "if_omitted": if_omitted},
        },
    }


_GROUPS = {
    LAB1: [
        _node(
            "raw_nhwc_tensor", "原始 RGB 像素", "data", "raw_batch", "(2, 96, 96, 3)",
            LAB01, "raw_batch",
            ("随机整数", "每图 96×96×3", "原始 RGB 批次 · uint8", "(2, 96, 96, 3)"),
            ("把两张模拟切片按批次组织起来。", "类似存储 RGB 三元组的连续字节缓冲区。",
             ["像素存储", "形状与步长"], "Lab 01 任务 1", ["torch.randint"]),
            ("保留每个像素的三个颜色分量。", "后续预处理会失去维度和像素范围的起点。"),
        ),
        _node(
            "preprocess_batch", "布局、数值与设备", "function", "preprocess_batch", "(B, 3, 96, 96)",
            LAB01, "preprocess_batch",
            ("原始 RGB 批次 · uint8", "(2, 96, 96, 3)",
             "预处理批次 · float32", "(2, 3, 96, 96)"),
            ("重排视图的轴，再转浮点、缩放并搬运。",
             "类似先构造带新步长的视图，再将数据转换到目标缓冲区。",
             ["临时张量引用", "目标设备"], "Lab 01 任务 1", ["permute", "float", "to"]),
            ("满足卷积模型的布局和设备约定。", "通道可能错位，输入与模型也可能位于不同设备。"),
            "lab01_preprocess",
        ),
        _node(
            "linear_forward", "手写线性前向", "function", "x_data @ w + b", "(128, 1)",
            LAB01, "y_pred",
            ("特征 Tensor + 参数 Tensor", "x (128, 1), w (1, 1), b (1,)",
             "预测 Tensor", "(128, 1)"),
            ("用一组共享参数为每个样本计算标量预测。", "类似矩阵乘法加广播偏置。",
             ["输入和参数的引用", "Autograd 保存的中间值"],
             "手写梯度下降循环", ["Tensor.__matmul__", "Tensor.__add__"]),
            ("让参数产生可与真值比较的预测。", "损失无法衡量当前参数的拟合效果。"),
        ),
        _node(
            "mse_loss", "均方误差", "function", "((y_pred - y_true) ** 2).mean()", "()",
            LAB01, "loss",
            ("预测与真值 Tensor", "两者均为 (128, 1)", "标量 Tensor", "()"),
            ("先对齐样本求平方误差，再取均值。", "类似逐元素计算后执行 std::reduce。",
             ["可求导的标量及其 grad_fn"], "手写梯度下降循环",
             ["Tensor.__sub__", "Tensor.pow", "Tensor.mean"]),
            ("将整批误差归约为优化目标。", "真值维度写错时，广播可能让不同样本相互比较。"),
        ),
        _node(
            "autograd_backward", "反向传播与梯度累加", "function", "loss.backward()", "w.grad + b.grad",
            LAB01, "loss.backward",
            ("标量损失 Tensor", "()", "叶子参数的梯度缓冲", "w.grad (1, 1), b.grad (1,)"),
            ("沿计算图应用链式法则，把梯度累加到叶子张量的 grad。",
             "类似逆向遍历运算依赖图，按参数地址累加贡献。",
             ["计算图", "叶子参数的梯度缓冲"], "训练循环", ["Tensor.backward"]),
            ("计算误差对每个参数的变化率。", "缺少梯度时无从更新参数，漏清梯度会叠加历史贡献。"),
            "lab01_autograd",
        ),
        _node(
            "sgd_step", "SGD 更新与清梯度", "object", "torch.no_grad() / torch.optim.SGD", "w, b",
            LAB01, "optimizer.step",
            ("可训练参数和梯度", "w (1, 1), b (1,)", "原地更新后的参数", "w (1, 1), b (1,)"),
            ("手写更新与优化器调用表达同一训练步骤。",
             "类似持有参数引用的更新器，步进时就地写回。",
             ["参数引用", "学习率", "优化器参数组"], "Lab 01 任务 2 和任务 3",
             ["torch.no_grad", "Optimizer.zero_grad", "Optimizer.step"]),
            ("用梯度改善下一轮预测并明确梯度的生命周期。", "没有更新时模型参数将保持初始值。"),
        ),
    ],
    LAB2: [
        _node(
            "fashion_dataset", "Fashion-MNIST 数据集", "object", "FashionMNIST + Subset", "(1, 28, 28)",
            LAB02, "train_ds / val_ds",
            ("索引 int", "单个样本", "tuple[Tensor, int]", "图 (1, 28, 28) + 类别 ID"),
            ("Dataset 定义索引取样，Subset 将局部索引映射到原数据集。",
             "类似带索引映射的容器视图。", ["原数据集引用", "子集索引", "图像变换"],
             "DataLoader 取样", ["Subset.__getitem__", "FashionMNIST.__getitem__", "Normalize"]),
            ("为训练与验证提供统一的单样本接口。", "取样、变换和标签的一致性需要调用方手动维护。"),
        ),
        _node(
            "dataloader_batch", "DataLoader 批处理加载器", "object",
            "torch.utils.data.DataLoader", "(64, 1, 28, 28) + (64,)",
            LAB02, "train_loader / val_loader",
            ("Dataset + Sampler", "单样本 (1, 28, 28) + int",
             "tuple[Tensor, Tensor]", "图 (B, 1, 28, 28) float32 + 标签 (B,) int64"),
            ("迭代时按 Sampler 的索引顺序取样并拼批。",
             "类似组合了数据源引用、索引迭代器和拼批函数的对象。",
             ["dataset", "sampler", "batch_sampler", "collate_fn"], "训练与验证的 batch 循环",
             ["sampler.__iter__", "dataset.__getitem__", "default_collate"]),
            ("把多个样本组织成可并行计算的张量，验证时保留稳定顺序。",
             "逐张计算会减少并行度，验证打乱会使错例顺序随迭代变化。"),
            "lab02_dataloader",
        ),
        _node(
            "simple_mlp", "两层全连接分类器", "module", "SimpleMLP", "(B, 10)",
            LAB02, "SimpleMLP",
            ("图像 batch Tensor", "(B, 1, 28, 28)", "logits Tensor", "(B, 10)"),
            ("按样本展平后交给两层全连接，ReLU 提供非线性。",
             "类似组合了多个可调用层的函数对象，层对象持有各自参数。",
             ["net", "Linear 权重和偏置", "Dropout 概率"], "训练或验证循环",
             ["Flatten", "Linear", "ReLU", "Dropout"]),
            ("把像素映射到各类别的原始得分。", "缺少非线性时两层 Linear 可合并为一层仿射变换。"),
            "lab02_mlp",
        ),
        _node(
            "cross_entropy", "交叉熵分类损失", "object", "nn.CrossEntropyLoss", "()",
            LAB02, "criterion",
            ("logits + 类别 ID", "(B, 10) + (B,)", "标量 Tensor", "()"),
            ("对 logits 执行稳定的对数归一化并取出目标类的负对数概率。",
             "类似将稳定归一化和索引归约封装为一个可调用对象。",
             ["归约策略", "可选类别权重"], "train_one_epoch / evaluate",
             ["LogSoftmax", "NLLLoss"]),
            ("让分类错误能产生可用于反传的损失。",
             "先做 Softmax 会把概率当原始得分再归一化，改变训练目标。"),
        ),
        _node(
            "train_loop", "训练一轮", "function", "train_one_epoch", "avg_loss + acc",
            LAB02, "train_one_epoch",
            ("模型、加载器、损失、优化器", "每批 (B, 1, 28, 28) + (B,)",
             "tuple[float, float]", "样本加权平均 loss、准确率"),
            ("训练模式启用 Dropout，并逐批计算梯度、更新模型。",
             "类似在每次迭代中就地更新同一个模型对象。",
             ["模型与优化器引用", "样本数", "损失和命中计数"], "Lab 02 的 Epoch 循环",
             ["model.train", "optimizer.zero_grad", "loss.backward", "optimizer.step"]),
            ("用训练样本改善模型的预测。", "漏清梯度会将上一批的梯度加到这一批。"),
        ),
        _node(
            "eval_loop", "验证一轮", "function", "evaluate", "avg_loss + acc",
            LAB02, "evaluate",
            ("模型、验证加载器、损失", "每批 (B, 1, 28, 28) + (B,)",
             "tuple[float, float]", "样本加权平均 val_loss、val_acc"),
            ("验证模式关闭 Dropout，无需建立求导图，只统计预测表现。",
             "类似读取模型状态并累计评分的函数。",
             ["模型引用", "样本数", "损失和命中计数"], "Lab 02 的 Epoch 循环",
             ["model.eval", "torch.inference_mode", "loss.item", "logits.argmax"]),
            ("检查模型在保留样本上的表现。", "漏写 eval 会使 Dropout 在验证期间继续随机丢弃。"),
        ),
    ],
    LAB3: [
        _node(
            "cifar_transforms", "CIFAR-10 预处理", "function", "train_tf / eval_tf", "(3, 32, 32)",
            LAB03, "train_tf / eval_tf",
            ("单张 PIL RGB", "32×32 像素", "预处理并拼批 · float32", "(B, 3, 32, 32)"),
            ("训练链包含颜色抖动，两条链都做张量化和 RGB 通道标准化。",
             "类似两条共享基础步骤的图像算子链。",
             ["变换序列", "每通道均值和标准差"], "CIFAR10.__getitem__",
             ["ColorJitter", "ToTensor", "Normalize"]),
            ("给网络输入固定布局，让验证预处理可重复。", "训练和验证可能收到布局或数值分布不同的图像。"),
        ),
        _node(
            "conv_stage1", "卷积 Stage 1 与特征图", "module", "MiniCIFARCNN.stage1 / fmap", "(B, 32, 16, 16)",
            LAB03, "self.stage1 / fmap",
            ("RGB batch Tensor", "(B, 3, 32, 32)", "激活 Tensor", "(B, 32, 16, 16)"),
            ("卷积提取局部响应，池化使空间边长减半。",
             "类似对每组卷积核复用滑窗算子，再按块取最大值。",
             ["卷积核", "BN 参数与运行统计"], "MiniCIFARCNN.forward 和特征图单元",
             ["Conv2d", "BatchNorm2d", "ReLU", "MaxPool2d"]),
            ("保留局部空间结构并为后续层提供特征。", "缺少池化时空间尺寸与后续预算预期不符。"),
            "lab03_feature_maps",
        ),
        _node(
            "conv_stage2_3", "卷积 Stage 2 和 Stage 3", "module", "MiniCIFARCNN.stage2 / stage3", "(B, 128, 4, 4)",
            LAB03, "self.stage2 / self.stage3",
            ("激活 Tensor", "(B, 32, 16, 16)", "激活 Tensor", "(B, 128, 4, 4)"),
            ("两级卷积块拓宽通道、缩小空间网格。",
             "类似串联两个同结构、参数和通道数各自独立的算子对象。",
             ["Stage 2 参数", "Stage 3 参数"], "MiniCIFARCNN.forward",
             ["stage2", "stage3"]),
            ("让深层单元组合更多局部特征。", "下游分类头接收的通道数会与约定不符。"),
            "lab03_cnn_stages",
        ),
        _node(
            "adaptive_avg_pool", "全局平均池化", "module", "AdaptiveAvgPool2d((1, 1))", "(B, 128, 1, 1)",
            LAB03, "self.pool",
            ("空间激活 Tensor", "(B, 128, 4, 4)", "逐通道均值 Tensor", "(B, 128, 1, 1)"),
            ("将每个通道的空间网格归约为一个均值。",
             "类似在每个样本、每个通道上独立调用平均规约。",
             ["目标输出尺寸 (1, 1)"], "MiniCIFARCNN.forward", ["AdaptiveAvgPool2d.forward"]),
            ("让分类头输入长度只取决于通道数。", "直接展平会让 Linear 的输入长度跟着分辨率变化。"),
        ),
        _node(
            "linear_head", "10 类分类头", "module", "Flatten → Dropout → Linear", "(B, 10)",
            LAB03, "self.head",
            ("池化后的 Tensor", "(B, 128, 1, 1)", "logits Tensor", "(B, 10)"),
            ("展平每个样本的通道特征并映射成类别分数。",
             "类似一个顺序调用器持有正则化算子和矩阵乘法层。",
             ["Dropout 状态", "Linear 权重和偏置"], "MiniCIFARCNN.forward",
             ["Flatten", "Dropout", "Linear"]),
            ("把通道响应转成具体类别的可比较分数。", "128 个特征值无法直接对应 10 个类别。"),
        ),
    ],
    TRAIN: [
        _node(
            "musedash_dataset", "切片数据集", "object", "MuseDashWindowDataset", "图像 + ID",
            DATASET, "MuseDashWindowDataset",
            ("类目录和样本索引", "empty / hit / gear / hold", "样本元组",
             "RGB PIL 或 CHW Tensor + ID + 可选路径"),
            ("初始化建立路径和标签索引，取样时才解码图像。",
             "类似持有 vector<pair<path, int>> 与可选变换函数的懒加载容器。",
             ["samples", "class_counts", "transform", "return_path"], "DataLoader",
             ["_scan_samples", "__len__", "__getitem__", "Image.open"]),
            ("固定类别顺序并减小常驻内存开销。", "类别排列错位会使训练与推理解释同一输出列时发生冲突。"),
        ),
        _node(
            "v1_transforms", "训练增强和验证预处理", "function", "build_train_transform / build_eval_transform",
            "(3, 64, 64)", TRANSFORMS, "build_train_transform / build_eval_transform",
            ("RGB PIL", "例如 96×96", "Tensor float32", "(3, 64, 64)"),
            ("训练链可模拟 Fever 变色和轻微位移，验证链保持确定性。",
             "类似工厂创建两条共享 Resize 和 Normalize 的算子序列。",
             ["Compose 的算子列表", "RGB 标准化常量", "增强参数"], "Dataset 或 WindowClassifierPerception",
             ["Resize", "ColorJitter", "RandomAffine", "ToTensor", "Normalize", "RandomErasing"]),
            ("统一模型输入分布，对训练样本增加可控变化。", "随机验证增强会让同一张图的预测随评估轮次波动。"),
            "v1_transforms",
        ),
        _node(
            "class_weights", "按类别频率加权", "function", "compute_class_weights", "(4,)",
            DATASET, "compute_class_weights",
            ("类别计数 list[int]", "按 empty、hit、gear、hold 排列",
             "权重 Tensor float32", "(4,)"),
            ("把样本数变成平滑反频率权重，非零权重归一到均值 1。",
             "类似对固定顺序的计数数组做逐项映射，再归约归一化。",
             ["本次计算的计数与非零掩码"], "训练脚本构建分类损失时", ["torch.pow", "Tensor.mean"]),
            ("提高少数类误判在损失中的相对代价。", "大量 empty 样本可能掩盖模型对 gear 和 hold 的识别缺陷。"),
            "v1_dataset_weights",
        ),
        _node(
            "simple_musedash_cnn", "V1 四类 CNN", "module", "SimpleMuseDashCNN", "(B, 4)",
            MODEL, "SimpleMuseDashCNN",
            ("标准化 RGB batch", "(B, 3, 64, 64)", "logits Tensor", "(B, 4)"),
            ("四个 ConvBlock 后接全局平均池化和分类头。",
             "类似由对象树管理子层生命周期的可调用模型。",
             ["features", "pool", "classifier", "参数与 BN 缓冲"], "训练器和感知器",
             ["ConvBlock", "AdaptiveAvgPool2d", "Linear"]),
            ("为固定判定窗输出四类原始得分。", "训练器和感知器都会缺少约定顺序的类别输出。"),
            "v1_cnn_forward",
        ),
        _node(
            "trainer_amp_loop", "Epoch 训练与 AMP", "function", "train_one_epoch", "train_loss + train_acc",
            TRAINER, "train_one_epoch",
            ("模型、batch、损失、优化器", "图 (B, 3, 64, 64) + 标签 (B,)",
             "dict[str, float]", "train_loss、train_acc"),
            ("逐批清梯度、前向、反传和更新，CUDA 路径可启用 AMP。",
             "类似训练循环借用模型和更新器，并累加每批样本统计。",
             ["模型和优化器引用", "可选 GradScaler", "损失和样本计数"], "scripts/train.py",
             ["autocast", "backward", "clip_grad_norm_", "Optimizer.step"]),
            ("更新权重并按样本汇总训练指标。", "将所有批次等权平均会高估末尾小批次对指标的贡献。"),
            "v1_train_step",
        ),
        _node(
            "checkpoint_eval", "验证指标与 checkpoint", "function", "evaluate_one_epoch + 训练脚本",
            "val_macro_f1 + 4×4", TRAINER, "evaluate_one_epoch",
            ("模型和验证加载器", "每批图像、标签、可选路径",
             "验证指标字典", "val_loss、val_acc、val_macro_f1、混淆矩阵"),
            ("验证器汇总指标，外层训练脚本按配置用指标挑选最佳 checkpoint。",
             "类似只读评分函数向外层调度器返回报告。",
             ["真值与预测列表", "错例路径与置信度"], "scripts/train.py",
             ["model.eval", "compute_classification_metrics", "export_misclassified_samples"]),
            ("保留可复现的模型选择依据与错例。", "总体准确率可能掩盖少数类表现。"),
        ),
    ],
    LIVE: [
        _node(
            "window_capture", "游戏窗口采集", "object", "WindowScreenCapture.grab", "(720, 1280, 3)",
            "src/io/screen_capture.py", "def grab",
            ("窗口采集配置", "1280×720 客户区", "tuple[np.ndarray, float]",
             "BGR (720, 1280, 3) + 单调时间戳 ms"),
            ("采集器抓取游戏窗口客户区并返回 BGR 帧与单调毫秒时间戳。",
             "类似用 RAII 管理底层句柄的采集器，通过返回值交出帧。",
             ["采集句柄", "窗口区域"], "scripts/run_ai.py", ["grab", "close"]),
            ("为同帧双轨推理和控制冷却提供统一输入。", "控制器将缺少图像或一致的帧时间基准。"),
        ),
        _node(
            "roi_crop", "裁剪并拼合上下轨", "object", "_crop_to_tensor → torch.stack", "(2, 3, 64, 64)",
            EVALUATOR, "_crop_to_tensor",
            ("BGR 帧 + 两个 ROIBox", "(720, 1280, 3) + 两个 96×96 判定窗",
             "Tensor float32", "(2, 3, 64, 64)"),
            ("裁出两个矩形，分别转 RGB 并预处理，再按上轨、下轨的顺序拼批。",
             "类似在图像内复制两块像素，再整理成一个固定布局的输入缓冲区。",
             ["x", "y", "width", "height", "上下轨张量"], "WindowClassifierPerception.predict",
             ["ROIBox.crop", "build_eval_transform", "torch.stack"]),
            ("隔离上下轨的固定判定区域。", "模型会看到与训练切片位置或范围不一致的输入。"),
        ),
        _node(
            "window_perception", "双轨分类与感知结果", "object", "WindowClassifierPerception",
            "(2, 4) → PerceptionResult", EVALUATOR, "WindowClassifierPerception.predict",
            ("两轨张量 + 模型", "(2, 3, 64, 64)",
             "PerceptionResult", "upper/lower 各 4 个概率及置信度"),
            ("两轨合并前向，结果封装为两条 LanePrediction。",
             "类似感知对象持有模型引用和两个 ROI 值，返回结构化结果。",
             ["model", "transform", "upper_roi", "lower_roi", "class_names"], "本地实机循环",
             ["model", "torch.softmax", "_to_lane_prediction"]),
            ("把像素解释为规则控制器可以消费的双轨预测。",
             "下游无法区分轨道、类别和置信度。"),
            "v1_live_perception",
        ),
        _node(
            "v1_rule_controller", "双轨规则控制器", "object", "V1RuleController.decide", "KeyActions",
            CONTROLLER, "V1RuleController.decide",
            ("PerceptionResult + 时间戳", "upper / lower + float ms", "KeyActions", "0 至多条动作"),
            ("按置信度、连续帧和冷却规则，把预测转为点击、按下或松开。",
             "类似持有两份轨道状态的有限状态机。",
             ["键位", "冷却时间", "_LaneState", "长按宽容帧数"],
             "scripts/run_ai.py", ["_confirmed_class", "KeyAction", "KeyActions"]),
            ("让同一事件在跨帧观测下产生受控动作。", "同一个音符可能重复点击，长按也可能提前松手。"),
            "v1_live_controller",
        ),
        _node(
            "input_driver", "按键指令交付", "module", "KeyAction / KeyActions", "tap / press / release",
            INTERFACES, "KeyAction / KeyActions",
            ("KeyActions", "轨道、键位、动作、时长和原因",
             "键盘输入事件", "短按、按下或释放"),
            ("实机循环将决策产生的指令交给键盘后端执行。",
             "类似命令对象队列交给设备适配器执行。",
             ["按键映射", "每帧指令列表"], "scripts/run_ai.py", ["KeyActions.is_empty", "键盘后端"]),
            ("将决策落到游戏可接收的输入事件。", "控制器生成的指令不会传给游戏。"),
        ),
    ],
}

def _lane(
    role: str, title: str, badge: str, description: str, step_ids: list[str],
    *, is_loop_body: bool = False,
) -> dict[str, Any]:
    return {
        "id": role, "role": role, "title": title, "badge": badge, "description": description,
        "is_loop_body": is_loop_body, "step_ids": step_ids,
    }


def _pipeline(
    pipeline_id: str, stage_id: str, title: str, subtitle: str,
    lanes: list[dict[str, Any]], edges: list[tuple[str, str, str, str, str | None, str]],
    *, loop: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    return {
        "id": pipeline_id,
        "stage_id": stage_id,
        "title": title,
        "subtitle": subtitle,
        "loop_context": dict(zip(("outer_label", "inner_label", "cycle_note"), loop, strict=True))
        if loop else None,
        "lanes": lanes,
        "edges": [
            {
                "id": f"{source}__{target}",
                "pipeline_id": pipeline_id,
                "stage_id": stage_id,
                "source": source,
                "target": target,
                "label": label,
                "shape_hint": shape,
                "structure_id": structure_id,
                "kind": kind,
            }
            for source, target, label, shape, structure_id, kind in edges
        ],
    }


_PIPELINES = [
    _pipeline(
        "lab01_preprocess_pipe", LAB1, "任务 A · 图像张量布局预处理", "让卷积能按通道读取两张图",
        [_lane("main", "生成与转换", "像素到张量", "把通道移到前面，将像素缩放后送到目标设备。",
               ["raw_nhwc_tensor", "preprocess_batch"])],
        [("raw_nhwc_tensor", "preprocess_batch", "原始 RGB 像素", "(2, 96, 96, 3) uint8",
          "s_lab01_raw_batch", "flow")],
    ),
    _pipeline(
        "lab01_autograd_pipe", LAB1, "任务 B · 手写线性回归", "用同一组数字样本反复改进参数",
        [_lane("train", "前向、误差、反向、更新", "参数更新", "每一步都用全部 128 对合成样本。",
               ["linear_forward", "mse_loss", "autograd_backward", "sgd_step"], is_loop_body=True)],
        [
            ("linear_forward", "mse_loss", "逐样本预测", "(128, 1)", None, "flow"),
            ("mse_loss", "autograd_backward", "均方误差", "()", None, "flow"),
            ("autograd_backward", "sgd_step", "参数梯度", "(1, 1) + (1,)", "s_lab01_params_grad", "flow"),
            ("sgd_step", "linear_forward", "用新参数再预测", "w (1, 1), b (1,)",
             "s_lab01_params_grad", "loop_back"),
        ],
        loop=("手写 SGD · 200 步", "每步使用全部 128 对样本", "更新并清零梯度后，用新参数重新计算预测。"),
    ),
    _pipeline(
        "lab02_mlp_pipe", LAB2, "Fashion-MNIST 训练与验证闭环", "每轮先训练更新参数，再切换只读模式验证评分",
        [
            _lane("setup", "准备数据与拼批", "数据入口", "训练和验证各自拥有独立 DataLoader（训练打乱、验证顺序固定）。",
                  ["fashion_dataset", "dataloader_batch"]),
            _lane("main", "被两条分支复用的核心组件", "共享前向与损失", "训练和验证都会先各自切好模式，再在各自的 Batch 循环中调用模型与损失。",
                  ["simple_mlp", "cross_entropy"], is_loop_body=True),
            _lane("train", "① 训练分支 · 先跑完整个训练 Batch 循环", "model.train()", "先设 model.train()，再逐批前向、算损、清梯度、反传并更新参数。",
                  ["train_loop"], is_loop_body=True),
            _lane("eval", "② 验证分支 · 整轮训练后再跑验证 Batch 循环", "model.eval()", "先设 model.eval() + inference_mode()，再逐批只读前向并统计验证损失与准确率。",
                  ["eval_loop"], is_loop_body=True),
        ],
        [
            ("fashion_dataset", "dataloader_batch", "按索引取样", "(1, 28, 28) + int", "s_lab02_dataset", "flow"),
            ("dataloader_batch", "simple_mlp", "图像批次", "(B, 1, 28, 28)", "s_lab02_images_batch", "flow"),
            ("dataloader_batch", "cross_entropy", "同批标签", "(B,)", "s_lab02_labels_batch", "merge"),
            ("simple_mlp", "cross_entropy", "类别原始得分", "(B, 10)", "s_lab02_mlp_logits", "flow"),
            ("cross_entropy", "train_loop", "训练批内反向更新", "()", "s_lab02_ce_loss", "branch"),
            ("cross_entropy", "eval_loop", "验证批内只读汇总", "()", "s_lab02_ce_loss", "branch"),
            ("train_loop", "simple_mlp", "更新参数进入下一训练批", "模型参数 · 形状不变", None, "loop_back"),
        ],
        loop=("Epoch 外层循环（先训练 → 再验证）", "两条分支各自按 Batch 循环（每批 ≤ 64 张）",
              "每轮先由 train_one_epoch 开启 model.train() 逐批更新权重，整轮结束后再由 evaluate 开启 model.eval() + inference_mode() 逐批只读评分。"),
    ),
    _pipeline(
        "lab03_cnn_pipe", LAB3, "CIFAR-10 卷积特征提取", "跟踪一批图像从 RGB 到 10 个分类得分",
        [_lane("main", "卷积、降采样与分类", "前向主链", "先保留空间位置提取特征，再把每张图压成一排得分。",
               ["cifar_transforms", "conv_stage1", "conv_stage2_3", "adaptive_avg_pool", "linear_head"])],
        [
            ("cifar_transforms", "conv_stage1", "标准化 RGB 批次", "(B, 3, 32, 32)", "s_lab03_cifar_batch", "flow"),
            ("conv_stage1", "conv_stage2_3", "浅层特征", "(B, 32, 16, 16)", "s_lab03_stage1_fmap", "flow"),
            ("conv_stage2_3", "adaptive_avg_pool", "深层特征", "(B, 128, 4, 4)", "s_lab03_stage3_fmap", "flow"),
            ("adaptive_avg_pool", "linear_head", "每通道一个平均值", "(B, 128, 1, 1)", "s_lab03_pooled", "flow"),
        ],
    ),
    _pipeline(
        "v1_train_pipe", TRAIN, "Muse Dash V1 训练与验证管线", "从切片目录到按验证指标选出的模型权重",
        [
            _lane("setup", "样本索引与图像处理", "数据入口", "建立训练和验证的样本索引，按需读图、变换和拼批。",
                  ["musedash_dataset", "v1_transforms"]),
            _lane("auxiliary", "按训练集计数配权", "并行支路", "为交叉熵准备四类权重。",
                  ["class_weights"]),
            _lane("train", "① 训练分支 · 逐批更新（Batch 循环）", "model.train()", "逐批前向算四类得分，配合 AMP 与类别加权反传更新权重。",
                  ["simple_musedash_cnn", "trainer_amp_loop"], is_loop_body=True),
            _lane("eval", "② 验证与择优保存 · 整轮训练结束后执行", "model.eval()", "先按验证 Batch 只读算 Macro-F1 与混淆矩阵，再由外层脚本择优保存 best.pth。",
                  ["checkpoint_eval"], is_loop_body=True),
        ],
        [
            ("musedash_dataset", "v1_transforms", "取出单张切片", "PIL RGB + 类别 ID", "s_v1_dataset", "flow"),
            ("musedash_dataset", "class_weights", "训练集每类计数", "list[int]，长度 4", "s_v1_dataset", "branch"),
            ("v1_transforms", "simple_musedash_cnn", "训练图像拼批", "(B, 3, 64, 64)", "s_v1_train_batch", "flow"),
            ("class_weights", "trainer_amp_loop", "加权交叉熵", "(4,) 类别权重", "s_v1_class_weights", "merge"),
            ("simple_musedash_cnn", "trainer_amp_loop", "训练类别得分", "(B, 4)", "s_v1_logits_and_metrics", "flow"),
            ("trainer_amp_loop", "simple_musedash_cnn", "更新后处理下一训练批", "模型参数 · 形状不变", None, "loop_back"),
            ("trainer_amp_loop", "checkpoint_eval", "整轮训练结束后的模型", "模型参数和 BN 缓冲", None, "branch"),
            ("v1_transforms", "checkpoint_eval", "验证图像、标签与路径", "(B, 3, 64, 64) + (B,) + 路径", None, "merge"),
            ("class_weights", "checkpoint_eval", "沿用同一个损失对象", "(4,) 类别权重", "s_v1_class_weights", "merge"),
        ],
        loop=("Epoch 外层循环（① 训练 → ② 验证 → ③ 择优保存）", "训练与验证各自按 Batch 迭代（默认 ≤ 64 张）",
              "每轮先在训练分支逐批更新 CNN，整轮结束后进入验证分支只读评估，最后由外层 scripts/train.py 按 Macro-F1 新高保存 best.pth。"),
    ),
    _pipeline(
        "v1_live_pipe", LIVE, "V1 实机采集、推理与控制", "在一帧内判断上轨和下轨",
        [_lane("main", "采集、感知、规则与发键", "逐帧主链", "采集一帧、合并两轨推理，再按控制规则交付指令。",
               ["window_capture", "roi_crop", "window_perception", "v1_rule_controller", "input_driver"],
               is_loop_body=True)],
        [
            ("window_capture", "roi_crop", "整帧像素", "(720, 1280, 3) BGR", "s_live_frame_bgr", "flow"),
            ("roi_crop", "window_perception", "两个判定窗合批", "(2, 3, 64, 64) RGB",
             "s_live_roi_batch", "flow"),
            ("window_perception", "v1_rule_controller", "双轨预测", "PerceptionResult", "s_live_perception", "flow"),
            ("v1_rule_controller", "input_driver", "本帧指令", "KeyActions", "s_live_key_actions", "flow"),
            ("input_driver", "window_capture", "进入下一帧", "下一张画面", None, "loop_back"),
        ],
        loop=("逐帧循环 · 目标 ≥60 FPS，默认 60 FPS", "单帧两轨 · 一次批量推理",
              "本帧处理结束后按目标帧周期节流，再抓取下一帧，控制器保留跨帧状态。"),
    ),
]

def _axis(
    axis: str, symbol: str, size: str, meaning: str, example: str, color_role: str = "field",
) -> dict[str, str]:
    return {
        "axis": axis, "symbol": symbol, "size": size,
        "meaning": meaning, "example": example, "color_role": color_role,
    }


def _batch(size: str, example: str = "索引 0 表示本批第 1 张图。") -> dict[str, str]:
    return _axis("轴 0", "B", size, "这一批有多少张图。", example, "batch")


def _nchw(
    batch: dict[str, str], channels: tuple[str, str, str], side: str, spatial: str,
) -> list[dict[str, str]]:
    return [
        batch,
        _axis("轴 1", "C", *channels, "channel"),
        _axis("轴 2", "H", side, f"{spatial}从上到下的行数。", "索引 0 是最上面一行。", "height"),
        _axis("轴 3", "W", side, f"{spatial}从左到右的列数。", "索引 0 是最左边一列。", "width"),
    ]


def _structure(
    structure_id: str, stage_id: str, name: str, code_name: str, category: str,
    summary: str, shape: str, dtype: str, value_range: str,
    *, axes: list[dict[str, str]], evolution: tuple[str, str, str, str, str],
    slices: list[tuple[str, str, str]], produced_by: list[str], consumed_by: list[str],
    probe_id: str | None = None, extra_note: str = "",
) -> dict[str, Any]:
    from_label, from_shape, to_label, to_shape, why_changed = evolution
    return {
        "id": structure_id,
        "stage_id": stage_id,
        "name": name,
        "code_name": code_name,
        "category": category,
        "summary": summary,
        "shape_display": shape,
        "dtype": dtype,
        "value_range": value_range,
        "axes": axes,
        "evolution": {
            "from_label": from_label, "from_shape": from_shape, "current_shape": shape,
            "to_label": to_label, "to_shape": to_shape, "why_changed": why_changed,
        },
        "slices": [
            {"expr": expr, "result_shape": result_shape, "meaning": meaning}
            for expr, result_shape, meaning in slices
        ],
        "flow_links": {"produced_by": produced_by, "consumed_by": consumed_by},
        "probe_id": probe_id,
        "extra_note": extra_note,
    }


_RGB = ("3", "红、绿、蓝各有一张独立的颜色平面。", "索引 0 取红色平面。")
_LAB_B = "B ≤ 64（主实验满批 64）"
_V1_B = "B ≤ 配置的 batch_size（默认 64）"
_V1_CLASSES = "0=empty、1=hit、2=gear、3=hold"
_IMAGENET_RANGE = "R 约 [-2.118, 2.249]，G 约 [-2.036, 2.429]，B 约 [-1.804, 2.640]"
_LOGIT_RANGE = "可正可负，随模型和输入变化。原始得分无需加起来等于 1。"
_ACTIVATION_RANGE = "≥ 0（经过 ReLU），无固定上限"

_STRUCTURES = [
    _structure(
        "s_lab01_raw_batch", LAB1, "原始 RGB 像素批次", "raw_batch", "tensor",
        "用随机整数模拟两张 RGB 截图切片，每个像素用三个字节表示颜色。",
        "(2, 96, 96, 3)", "torch.uint8", "整数 0～255（含两端）",
        axes=[
            _batch("2", "索引 0 和 1 分别模拟上轨与下轨。"),
            _axis("轴 1", "H", "96", "每张图从上到下的像素行。", "索引 0 是最上面一行。", "height"),
            _axis("轴 2", "W", "96", "每张图从左到右的像素列。", "索引 0 是最左边一列。", "width"),
            _axis("轴 3", "C", "3", "每个像素按红、绿、蓝顺序存三项。", "索引 2 取蓝色分量。", "channel"),
        ],
        evolution=("torch.randint 生成像素", "0～255 的独立整数", "预处理输出 x_ready",
                   "(2, 3, 96, 96) float32", "通道轴移到前面，再转浮点并除以 255。"),
        slices=[
            ("raw_batch[0]", "(96, 96, 3)", "取第 1 张图。"),
            ("raw_batch[1, :, :, 2]", "(96, 96)", "取第 2 张图的蓝色平面。"),
            ("raw_batch[0, 1, 2, :]", "(3,)", "取第 1 张图第 2 行、第 3 列的 RGB 三个值。"),
        ],
        produced_by=["raw_nhwc_tensor"], consumed_by=["preprocess_batch"], probe_id="lab01_preprocess",
    ),
    _structure(
        "s_lab01_nchw_batch", LAB1, "预处理后的 NCHW 浮点批次", "x_ready（图鉴记作 x_nchw）", "tensor",
        "仍是同样两张图，不过每张图的 RGB 各放一整面，像素值缩放到 0 至 1。",
        "(2, 3, 96, 96)", "torch.float32", "[0.0, 1.0]",
        axes=_nchw(_batch("2", "索引 0 仍是模拟上轨图。"), _RGB, "96", "图像"),
        evolution=("原始批次 raw_batch", "(2, 96, 96, 3) uint8", "Notebook 自测",
                   "(2, 3, 96, 96) float32", "permute 保留像素归属，除以 255 缩放，to 把结果搬到目标设备。"),
        slices=[
            ("x_ready[0]", "(3, 96, 96)", "取第 1 张图，通道轴仍在最前面。"),
            ("x_ready[0, :, 1, 2]", "(3,)", "同一位置的 RGB 值，可与 raw_batch[0, 1, 2, :] 除以 255 的结果对照。"),
            ("x_ready[:, 0]", "(2, 96, 96)", "同时取两张图的红色平面。"),
        ],
        produced_by=["preprocess_batch"], consumed_by=[], probe_id="lab01_preprocess",
        extra_note="用 permute 调轴；reshape 按原元素排列重解释形状，会把颜色与位置配错。",
    ),
    _structure(
        "s_lab01_reg_samples", LAB1, "回归样本与真值", "x_data / y_true", "tensor",
        "每行放一对数字：一个输入 x，一个带少量随机噪声的目标 y。",
        "(128, 1) + (128, 1)", "torch.float32",
        "x_data 在 [-2, 2]；y_true = 3.5x − 1.2 + 0.1 × 标准正态噪声，无固定上下限。",
        axes=[
            _axis("轴 0", "N", "128", "每行对应一条回归样本。", "两张表的第 1 行是一组配对的 x 和 y。", "batch"),
            _axis("轴 1", "F", "1", "每条样本有一个特征值，真值表同样每行一个目标。",
                  "x_data[0, 0] 是 −2.0。", "feature"),
        ],
        evolution=("均匀取点和加噪直线", "linspace 得到 (128,)", "线性预测和 MSE", "(128, 1) → ()",
                   "unsqueeze(1) 留出单独的特征轴，使预测和真值按行一一相减。"),
        slices=[
            ("x_data[:4]", "(4, 1)", "取前四条样本，保留特征轴。"),
            ("y_true[0, 0]", "标量 ()", "取第 1 条样本的目标数值。"),
            ("y_true[:, 0]", "(128,)", "移除单列轴；与 (128, 1) 的预测直接相减会广播成 (128, 128)。"),
        ],
        produced_by=[], consumed_by=["linear_forward", "mse_loss"],
    ),
    _structure(
        "s_lab01_params_grad", LAB1, "参数及各自的梯度", "w / b / w.grad / b.grad", "object",
        "w 控制斜率，b 控制整体上下移动。反向传播后，各自的 .grad 装着损失对它的变化率。",
        "w (1, 1)，b (1,)，各自的 .grad 同形", "torch.float32 张量；反传前 .grad 为 None",
        "参数从 0 开始；参数和梯度可正可负，随训练变化。",
        axes=[
            _axis("w 轴 0", "F_in", "1", "输入有一个特征。", "w[0] 取唯一输入特征对应的一行。", "feature"),
            _axis("w 轴 1", "F_out", "1", "每条样本只预测一个数。", "w[0, 0] 是这条直线的斜率参数。", "feature"),
            _axis("b 轴 0", "F_out", "1", "每个输出一项偏置，所有样本共用。",
                  "b[0] 是直线的截距参数。", "feature"),
            _axis("字段", "grad", "与参数同形", "反向传播将这次算出的梯度累加到对应参数。",
                  "w.grad[0, 0] 是斜率的梯度。"),
        ],
        evolution=("标量 MSE", "()", "下一轮线性预测", "w (1, 1)，b (1,)",
                   "backward 填充梯度；SGD 用 0.05 × 梯度更新参数，然后将梯度清零。"),
        slices=[
            ("w[0, 0]", "标量 ()", "读取斜率参数。"),
            ("b[0]", "标量 ()", "读取偏置参数。"),
            ("w.grad[0, 0]", "标量 ()", "在 backward 之后、清零之前读取斜率梯度。"),
            ("b.grad[:]", "(1,)", "读取全部偏置梯度，保留一维。"),
        ],
        produced_by=["autograd_backward", "sgd_step"], consumed_by=["linear_forward", "sgd_step"],
        probe_id="lab01_autograd",
    ),
    _structure(
        "s_lab02_dataset", LAB2, "Fashion-MNIST 训练集与验证集", "train_ds / val_ds", "dataset",
        "两个 Subset 各保存一组索引，让你从训练和测试分割中取出一张衣物图及其类别。",
        "len(train_ds)=6000，len(val_ds)=1000；单样本 (1, 28, 28) + int",
        "torch.utils.data.Subset；图像 torch.float32，标签 Python int",
        "图像 [-1, 1]；标签为整数 0～9",
        axes=[
            _axis("样本维", "N", "6000 / 1000", "训练与验证子集各自可取的样本数。",
                  "train_ds[0] 和 val_ds[0] 来自不同原始分割。", "batch"),
            _axis("样本字段 0", "image", "(1, 28, 28)", "一个灰度通道，28 行 × 28 列。", "train_ds[0][0] 是标准化后的图像。"),
            _axis("样本字段 1", "label", "1 个类别 ID", "图像的正确类别编号。", "编号 0 表示 T-shirt/top。", "class"),
        ],
        evolution=("FashionMNIST 原始训练/测试分割", "60,000 / 10,000 张 28×28 灰度图",
                   "DataLoader 拼批", "(B, 1, 28, 28) + (B,)",
                   "Subset 先限制可取索引；取出时变换图像，加载器再把单样本叠成批次。"),
        slices=[
            ("train_ds[0]", "(1, 28, 28) + int", "取第 1 个训练样本及其标签。"),
            ("val_ds[0][0]", "(1, 28, 28)", "只看第 1 个验证样本的图像张量。"),
            ("val_ds[0][1]", "Python int", "只看第 1 个验证样本的类别编号。"),
        ],
        produced_by=["fashion_dataset"], consumed_by=["dataloader_batch"],
    ),
    _structure(
        "s_lab02_images_batch", LAB2, "DataLoader 图像批次", "images（Notebook 循环中为 x）", "tensor",
        "把最多 64 张灰度衣物图叠在一起，让模型一次处理多张。",
        "(64, 1, 28, 28)（满批）", "torch.float32", "[-1, 1]（Normalize((0.5,), (0.5,))）",
        axes=_nchw(_batch(_LAB_B), ("1", "彩色信息没有单独三层，只有一层灰度亮度。",
                                      "通道索引 0 是整张灰度平面。"), "28", "图像"),
        evolution=("Dataset 单张灰度图", "(1, 28, 28)", "MLP 的 Flatten", "(B, 784)",
                   "拼批新增轴 0；Flatten 保留这一轴，把每张图的通道、高、宽串成 784 个输入值。"),
        slices=[
            ("images[0]", "(1, 28, 28)", "取第 1 张图，保留通道轴。"),
            ("images[0, 0, 14, 14]", "标量 ()", "取第 1 张图靠近中央的灰度值。"),
            ("images[:4, 0]", "(4, 28, 28)", "取前四张图的灰度平面，适合预览。"),
        ],
        produced_by=["dataloader_batch"], consumed_by=["simple_mlp"], probe_id="lab02_dataloader",
    ),
    _structure(
        "s_lab02_labels_batch", LAB2, "DataLoader 标签批次", "labels（Notebook 循环中为 y）", "tensor",
        "每张图对应一个正确类别编号，排列顺序与同批图像完全一致。",
        "(64,)（满批）", "torch.int64", "整数 0～9",
        axes=[_axis("轴 0", "B", _LAB_B, "标签表中每项对应同位置的图像。",
                    "labels[0] 是 images[0] 的正确类别。", "batch")],
        evolution=("各样本的标签", "每张图一个 int", "交叉熵与准确率比较", "(B, 10) + (B,) → ()",
                   "拼批把单个整数收成一列；损失用每个编号找出对应行的目标类得分。"),
        slices=[
            ("labels[0]", "标量 ()", "读出第 1 张图的类别 ID。"),
            ("labels[:4]", "(4,)", "读出前四张图的类别 ID。"),
            ("labels[-1:]", "(1,)", "取本批最后一张图的标签并保留批次轴。"),
        ],
        produced_by=["dataloader_batch"], consumed_by=["cross_entropy", "train_loop", "eval_loop"],
        probe_id="lab02_dataloader",
    ),
    _structure(
        "s_lab02_mlp_logits", LAB2, "MLP 原始类别得分", "logits", "tensor",
        "每张图得到一行 10 个分数，分数最大的那一列是模型猜的类别。",
        "(64, 10)（满批）", "torch.float32", _LOGIT_RANGE,
        axes=[
            _batch(_LAB_B),
            _axis("轴 1", "K", "10", "每列对应一种 Fashion-MNIST 类别。", "第 9 列（索引 8）对应 Bag。", "class"),
        ],
        evolution=("MLP 展平后的特征", "(B, 784)", "CrossEntropyLoss / argmax",
                   "损失 () / 类别 (B,)", "两层 Linear 把 784 个输入映射成 10 个原始得分。"),
        slices=[
            ("logits[0]", "(10,)", "看第 1 张图的完整得分表。"),
            ("logits[:, 8]", "(B,)", "比较一批图像对 Bag 这一类的原始得分。"),
            ("logits[0, 8]", "标量 ()", "只读第 1 张图对 Bag 的得分。"),
        ],
        produced_by=["simple_mlp"], consumed_by=["cross_entropy", "train_loop", "eval_loop"], probe_id="lab02_mlp",
        extra_note="训练直接把 logits 传给 CrossEntropyLoss；该损失内部完成 log-softmax。",
    ),
    _structure(
        "s_lab02_ce_loss", LAB2, "交叉熵标量损失", "loss", "scalar",
        "把一批预测里每张图对正确类别的惩罚平均成一个数，通常越小越好。",
        "()", "torch.float32", "≥ 0，无固定上限；越确信错误类别，惩罚可以越大。",
        axes=[_axis("标量", "loss", "1 个数，0 个物理轴", "默认 mean 归约后只剩本批平均损失。",
                    "10 类得分都相等时，交叉熵约为 ln(10) ≈ 2.303。")],
        evolution=("原始得分与正确类别", "(B, 10) + (B,)", "反向传播或汇总统计",
                   "参数梯度 / Python float", "按标签取负对数概率再求均值；汇总时乘回本批实际样本数。"),
        slices=[
            ("loss[()]", "标量 Tensor ()", "用空索引读取整个零维张量。"),
            ("loss.item()", "Python float", "取出数值，方便记录和汇总。"),
            ("loss.detach()", "标量 Tensor ()", "取共享同一存储的标量张量，用于观察且无需梯度。"),
        ],
        produced_by=["cross_entropy"], consumed_by=["train_loop", "eval_loop"],
    ),
    _structure(
        "s_lab03_cifar_batch", LAB3, "CIFAR-10 彩色图像批次", "imgs（图鉴记作 images）", "tensor",
        "每张 32×32 彩色图分成红、绿、蓝三面，加载器再把多张图叠成一批。",
        "(B, 3, 32, 32)", "torch.float32",
        "R 约 [-1.989, 2.059]，G 约 [-1.980, 2.126]，B 约 [-1.707, 2.116]",
        axes=_nchw(_batch(_LAB_B), _RGB, "32", "图像"),
        evolution=("CIFAR10 原始 PIL 图", "32×32 RGB", "卷积 Stage 1", "(B, 32, 16, 16)",
                   "先把像素转成 CHW 并逐通道标准化，拼批后卷积增加通道，池化缩小高宽。"),
        slices=[
            ("imgs[0]", "(3, 32, 32)", "取第 1 张彩色图。"),
            ("imgs[0, 1]", "(32, 32)", "取第 1 张图的绿色平面。"),
            ("imgs[0, :, 16, 16]", "(3,)", "看第 1 张图中央位置的三个标准化颜色值。"),
        ],
        produced_by=["cifar_transforms"], consumed_by=["conv_stage1"], probe_id="lab03_cnn_stages",
        extra_note="Notebook 只给训练变换加 ColorJitter。探针使用合成的单张 RGB 图。",
    ),
    _structure(
        "s_lab03_stage1_fmap", LAB3, "Stage 1 浅层特征图", "s1 / fmap（单图可视化）", "tensor",
        "第一段卷积为每张图生成 32 张小地图，地图上的数字表示这一通道在该位置的响应。",
        "(B, 32, 16, 16)", "torch.float32", _ACTIVATION_RANGE,
        axes=_nchw(_batch(_LAB_B),
                   ("32", "32 个学到的局部响应通道。", "通道 0 可独立画成一张 16×16 热图。"), "16", "特征图"),
        evolution=("标准化 RGB 批次", "(B, 3, 32, 32)", "卷积 Stage 2", "(B, 64, 8, 8)",
                   "卷积把 RGB 组合成 32 种响应，MaxPool2d(2) 取每个 2×2 区块的最大值，高宽减半。"),
        slices=[
            ("s1[0]", "(32, 16, 16)", "取第 1 张图的全部响应地图。"),
            ("s1[0, 0]", "(16, 16)", "取第 1 张图的第 1 张响应地图。"),
            ("s1[0, :8]", "(8, 16, 16)", "取第 1 张图前 8 个通道，可逐张画出来。"),
        ],
        produced_by=["conv_stage1"], consumed_by=["conv_stage2_3"], probe_id="lab03_feature_maps",
        extra_note="自测中的 s1 保留 B 轴。可视化单元把单张图的 B 轴去掉，得到 fmap (32, 16, 16)。",
    ),
    _structure(
        "s_lab03_stage3_fmap", LAB3, "Stage 3 深层特征图", "s3（深层特征 feat）", "tensor",
        "每张图有 128 张 4×4 小地图，后面的卷积用前面学到的响应组合出更复杂的特征。",
        "(B, 128, 4, 4)", "torch.float32", _ACTIVATION_RANGE,
        axes=_nchw(_batch(_LAB_B),
                   ("128", "128 种深层响应。", "索引 127 取最后一种特征。"), "4", "特征图"),
        evolution=("卷积 Stage 2", "(B, 64, 8, 8)", "全局平均池化", "(B, 128, 1, 1)",
                   "Stage 3 把通道加到 128，并把高宽减半；下一步把各通道的 16 个位置平均成 1 个数。"),
        slices=[
            ("s3[0]", "(128, 4, 4)", "取第 1 张图的深层特征。"),
            ("s3[0, 127]", "(4, 4)", "看第 1 张图最后一个通道的响应地图。"),
            ("s3[0, :, 1, 1]", "(128,)", "看同一个空间位置上所有通道的响应。"),
        ],
        produced_by=["conv_stage2_3"], consumed_by=["adaptive_avg_pool"], probe_id="lab03_cnn_stages",
    ),
    _structure(
        "s_lab03_pooled", LAB3, "全局平均池化输出", "pooled（self.pool 输出）", "tensor",
        "每张图的每个特征通道只保留一个平均数，表示这一通道在整张图上的总体响应。",
        "(B, 128, 1, 1)", "torch.float32", _ACTIVATION_RANGE,
        axes=_nchw(_batch(_LAB_B), ("128", "每个深层特征通道仍保留一项。",
                                       "索引 0 取第 1 个通道的平均响应。"), "1", "池化后网格"),
        evolution=("Stage 3 深层特征", "(B, 128, 4, 4)", "分类头中的 Flatten", "(B, 128)",
                   "先把每个通道的 4×4 压成 1×1；展平时去掉两个长度为 1 的空间轴。"),
        slices=[
            ("pooled[0]", "(128, 1, 1)", "取第 1 张图的所有通道均值，保留空间轴。"),
            ("pooled[0, 0, 0, 0]", "标量 ()", "取第 1 张图的第 1 个通道均值。"),
            ("pooled[:, :, 0, 0]", "(B, 128)", "取各图各通道的均值，形状与 Flatten 的输出相同。"),
        ],
        produced_by=["adaptive_avg_pool"], consumed_by=["linear_head"], probe_id="lab03_cnn_stages",
    ),
    _structure(
        "s_lab03_logits", LAB3, "CIFAR-10 原始类别得分", "logits", "tensor",
        "每张图得到飞机、汽车等 10 种类别的分数，分数最大的一项给出预测类别。",
        "(B, 10)", "torch.float32", _LOGIT_RANGE,
        axes=[
            _batch(_LAB_B),
            _axis("轴 1", "K", "10", "每列是一个 CIFAR-10 类别。", "索引 0 对应 airplane，索引 3 对应 cat。", "class"),
        ],
        evolution=("全局平均池化后展平", "(B, 128)", "损失或类别预测", "() 或 (B,)",
                   "Linear 把 128 项特征组合成 10 个分数；训练用交叉熵，选类别用 argmax(dim=1)。"),
        slices=[
            ("logits[0]", "(10,)", "阅读第 1 张图的 10 个类别分数。"),
            ("logits[:, 3]", "(B,)", "取本批每张图对 cat 的得分。"),
            ("logits[0, 3]", "标量 ()", "只看第 1 张图对 cat 的得分。"),
        ],
        produced_by=["linear_head"], consumed_by=[], probe_id="lab03_cnn_stages",
    ),
    _structure(
        "s_v1_dataset", TRAIN, "Muse Dash 判定窗切片数据集", "train_ds / val_ds: MuseDashWindowDataset", "dataset",
        "索引先记下每张图的路径和标签，DataLoader 取样时才打开图片。",
        "len=N；samples 每项 (Path, int)，class_counts 长度 4",
        "MuseDashWindowDataset；路径 pathlib.Path，标签 Python int，读图后为 PIL RGB 或变换后的 Tensor",
        f"默认标签 {_V1_CLASSES}；每类计数为非负整数。",
        axes=[
            _axis("样本维", "N", "随目录内容变化", "每个索引对应一个图像文件。",
                  "train_ds.samples[0] 可查询第一张图的路径和标签。", "batch"),
            _axis("samples 字段 0", "path", "1 个 Path", "照片在磁盘里的文件路径。", "如 empty/sample_0.png。"),
            _axis("samples 字段 1", "label", "1 个 ID", "根据图所在的类目录确定标签。",
                  "gear 目录里的图默认标为 2。", "class"),
            _axis("字段", "class_counts", "4", "按固定类别顺序记录各目录里有几张支持格式的图片。",
                  "class_counts[3] 记录 hold 的样本数。", "class"),
        ],
        evolution=("四类切片目录", "每类若干个图像文件", "按需读图、变换；按计数计算权重",
                   "(3, 64, 64) 图像 + 类别 ID；(4,) 权重",
                   "扫描目录建立轻量的样本索引；训练集计数供损失加权，读图时才解码像素。"),
        slices=[
            ("train_ds.samples[0]", "1 个 (Path, int) 元组", "查看第 1 个索引条目，只读路径和编号。"),
            ("train_ds.class_counts[2]", "Python int", "查看 gear 有多少条训练样本。"),
            ("train_ds[0][0]", "(3, 64, 64)", "按默认训练配置，读取第 1 张图并执行训练变换。"),
            ("val_ds[0][2]", "Python str", "训练脚本给验证集开了 return_path，可读回原文件路径。"),
        ],
        produced_by=["musedash_dataset"], consumed_by=["v1_transforms", "class_weights"], probe_id="v1_dataset_weights",
    ),
    _structure(
        "s_v1_slice_tensor", TRAIN, "单张处理后的 RGB 切片", "img（Dataset 取样时返回）", "tensor",
        "把判定窗缩到 64×64，转为三个颜色平面的浮点数；训练配置还可以给画面加变化。",
        "(3, 64, 64)", "torch.float32", f"{_IMAGENET_RANGE}（训练可选擦除填 0）",
        axes=[
            _axis("轴 0", "C", *_RGB, "channel"),
            _axis("轴 1", "H", "64", "单张切片的像素行。", "索引 0 是最上面一行。", "height"),
            _axis("轴 2", "W", "64", "单张切片的像素列。", "索引 0 是最左边一列。", "width"),
        ],
        evolution=("解码后的单张切片", "PIL RGB，例如 96×96", "DataLoader 拼批",
                   "(B, 3, 64, 64)", "Resize 统一高宽，ToTensor 把通道提前，Normalize 按 ImageNet 的均值和标准差缩放。"),
        slices=[
            ("img[0]", "(64, 64)", "读红色平面。"),
            ("img[:, 32, 32]", "(3,)", "看靠近中心的三个标准化颜色值。"),
            ("img[:, :8, :8]", "(3, 8, 8)", "取左上角 8×8 小块，保留所有颜色。"),
        ],
        produced_by=["v1_transforms"], consumed_by=["v1_transforms"], probe_id="v1_transforms",
        extra_note="图中的预处理步骤包含了紧接其后的拼批。验证和实机使用确定性变换。",
    ),
    _structure(
        "s_v1_train_batch", TRAIN, "V1 训练批次", "images / targets", "tensor",
        "这一批的图像和正确类别按相同顺序排列：第 i 张图就配第 i 个标签。",
        "images (B, 3, 64, 64) + targets (B,)", "images torch.float32；targets torch.int64",
        f"图像通道 {_IMAGENET_RANGE}；标签 {_V1_CLASSES}。",
        axes=[
            *_nchw(_batch(_V1_B), _RGB, "64", "切片"),
            _axis("targets 轴 0", "B", _V1_B, "每个标签与同位置切片成对。", "targets[0] 是 images[0] 的类别。", "batch"),
        ],
        evolution=("数据集取出多个样本", "每张 (3, 64, 64) + int", "CNN 和训练损失",
                   "(B, 4) logits + (B,) targets → ()",
                   "拼批时为图片新增 B 轴，把整数标签整成一维张量；前向读图片，交叉熵读得分和标签。"),
        slices=[
            ("images[0]", "(3, 64, 64)", "取第 1 张处理后的切片。"),
            ("targets[0]", "标量 ()", "取同一张切片的类别编号。"),
            ("images[:2, 0]", "(2, 64, 64)", "批内至少两张时，比较前两张的红色平面。"),
        ],
        produced_by=["v1_transforms"], consumed_by=["simple_musedash_cnn", "trainer_amp_loop"],
        probe_id="v1_train_step",
        extra_note="单批训练探针用 4 张合成图，像素仅缩放到 [0, 1]。正式训练走配置中的标准化变换。",
    ),
    _structure(
        "s_v1_class_weights", TRAIN, "平滑反频率类别权重", "class_weights", "tensor",
        "给较少见的类别更高的损失权重，避免满眼都是 empty 时其他类的错误被淹没。",
        "(4,)", "torch.float32", "非负；有样本的类权重均值为 1，空类为 0；总数为 0 时全为 1。",
        axes=[_axis("轴 0", "K", "4", f"每个类别对应一个权重，顺序为 {_V1_CLASSES}。",
                    "class_weights[3] 是 hold 样本的损失权重。", "class")],
        evolution=("训练集 class_counts", "list[int]，长度 4", "交叉熵的 weight",
                   "(4,) 权重；每批归约为标量损失 ()",
                   "默认对非零计数计算 (总数 / 该类计数) 的 0.5 次方，再除以非零权重均值。"),
        slices=[
            ("class_weights[0]", "标量 ()", "取 empty 的权重。"),
            ("class_weights[2:4]", "(2,)", "对照 gear 与 hold 的权重。"),
            ("class_weights[:]", "(4,)", "查看完整权重表，顺序与 logits 的 4 列一致。"),
        ],
        produced_by=["class_weights"], consumed_by=["trainer_amp_loop", "checkpoint_eval"], probe_id="v1_dataset_weights",
    ),
    _structure(
        "s_v1_cnn_features", TRAIN, "V1 四级卷积特征图", "feat", "tensor",
        "四个卷积块把一张 64×64 切片变成 256 张 4×4 小地图，每张图留下不同特征的空间响应。",
        "(B, 256, 4, 4)（默认 base_channels=32）",
        "torch.float32（CPU / 常规前向）；CUDA AMP 下可为低精度浮点", _ACTIVATION_RANGE,
        axes=_nchw(_batch(_V1_B), ("256", "最后一个卷积块输出的特征通道。",
                                  "索引 0 只取第 1 种深层响应。"), "4", "特征图"),
        evolution=("标准化切片批次", "(B, 3, 64, 64)", "全局平均池化",
                   "(B, 256, 1, 1)", "四次池化使高宽 64→32→16→8→4，卷积逐级输出 32→64→128→256 个通道。"),
        slices=[
            ("feat[0]", "(256, 4, 4)", "取第 1 张切片的所有深层特征。"),
            ("feat[0, 0]", "(4, 4)", "取其中第 1 个通道的空间响应。"),
            ("feat[0, :, 1, 1]", "(256,)", "读同一空间位置上的全部 256 种响应。"),
        ],
        produced_by=["simple_musedash_cnn"], consumed_by=["simple_musedash_cnn"], probe_id="v1_cnn_forward",
    ),
    _structure(
        "s_v1_logits_and_metrics", TRAIN, "四类得分与验证报告", "logits / val_stats", "object",
        "模型先给每张切片四个原始分数；验证器数清哪些类常被认错，再用指标挑值得保存的模型。",
        "logits (B, 4) → val_macro_f1 标量 + confusion_matrix (4, 4)",
        "logits 为浮点 Tensor（常规 float32，CUDA AMP 训练可用低精度）；F1 为 Python float；矩阵为 numpy.int64",
        "得分可正可负；Macro-F1 在 [0, 1]；混淆矩阵为非负整数计数。",
        axes=[
            _batch(_V1_B),
            _axis("logits 轴 1", "K", "4", f"一列对应一类，顺序为 {_V1_CLASSES}。",
                  "logits[0, 3] 是第 1 张图对 hold 的得分。", "class"),
            _axis("矩阵轴 0", "true", "4", "行号是正确类别。", "第 3 行（索引 2）是所有 gear 真值。", "class"),
            _axis("矩阵轴 1", "pred", "4", "列号是预测类别。", "第 2 列（索引 1）统计所有预测为 hit 的切片。", "class"),
            _axis("报告字段", "val_macro_f1", "1 个数", "有验证样本的类别各算 F1，再平等平均。",
                  "empty 样本更多，也只占这个平均值的一项。"),
        ],
        evolution=("池化后展平特征", "(B, 256)", "按验证指标保存 best.pth",
                   "标量分数 + 模型 checkpoint", "把逐图得分转成类别编号，再跨批累计真假对照和每类 F1。"),
        slices=[
            ("logits[0]", "(4,)", "看第 1 张切片的四类原始得分。"),
            ("val_stats['confusion_matrix'][2, 1]", "标量 numpy.int64", "数有多少 gear 被误判为 hit。"),
            ("val_stats['confusion_matrix'][3, :]", "(4,)", "看所有真实 hold 分别被判成哪一类。"),
            ("val_stats['val_macro_f1']", "Python float", "读本轮验证的宏平均 F1，默认以此选最佳权重。"),
        ],
        produced_by=["simple_musedash_cnn", "checkpoint_eval"],
        consumed_by=["trainer_amp_loop", "checkpoint_eval"], probe_id="v1_cnn_forward",
        extra_note="CNN 探针展示原始得分，验证报告由 evaluate_one_epoch 在完整验证集上汇总。",
    ),
    _structure(
        "s_live_frame_bgr", LIVE, "一整帧游戏画面", "frame_bgr", "tensor",
        "采集器把整个游戏窗口存成像素数组；每个像素依次存蓝、绿、红。",
        "(720, 1280, 3)（预期窗口尺寸）", "numpy.ndarray，元素为 numpy.uint8", "每个颜色分量为整数 0～255",
        axes=[
            _axis("轴 0", "H", "720", "从上到下的像素行，对应 y。", "索引 200 是默认上轨判定窗的顶边。", "height"),
            _axis("轴 1", "W", "1280", "从左到右的像素列，对应 x。", "索引 320 是默认两个判定窗的左边。", "width"),
            _axis("轴 2", "C", "3", "每个像素按 B、G、R 的顺序放三个数。",
                  "索引 0 取蓝色，索引 2 取红色。", "channel"),
        ],
        evolution=("mss 采集的窗口画面", "(720, 1280, 4) BGRA", "固定 ROI 裁剪", "各 (96, 96, 3) BGR",
                   "采集器去掉 Alpha；ROI 只复制上下轨的两个矩形，坐标从画面左上角算起。"),
        slices=[
            ("frame_bgr[200:296, 320:416]", "(96, 96, 3)", "按默认配置查看上轨判定窗。"),
            ("frame_bgr[430:526, 320:416]", "(96, 96, 3)", "按默认配置查看下轨判定窗。"),
            ("frame_bgr[200, 320, :]", "(3,)", "读取默认上轨窗左上角像素的 B、G、R 数值。"),
        ],
        produced_by=["window_capture"], consumed_by=["roi_crop"], probe_id="v1_live_perception",
        extra_note="grab 还会单独返回 ts_ms。数组索引先写行 y 再写列 x，ROIBox.crop 返回裁剪后的拷贝。",
    ),
    _structure(
        "s_live_roi_batch", LIVE, "上下轨合并推理批次", "batch（探针记作 roi_batch）", "tensor",
        "两张判定窗各自变换好后，按上轨在前、下轨在后的顺序送进同一次模型前向。",
        "(2, 3, 64, 64)", "torch.float32", _IMAGENET_RANGE,
        axes=_nchw(_batch("2", "batch[0] 是上轨，batch[1] 是下轨。"), _RGB, "64", "判定窗"),
        evolution=("两个 BGR 判定窗", "各 (96, 96, 3) uint8", "双轨分类 logits", "(2, 4)",
                   "先换成 RGB，再缩放、标准化并用 stack 新增轨道所在的批次轴，模型一次前向给出两行得分。"),
        slices=[
            ("batch[0]", "(3, 64, 64)", "读上轨预处理后的整张切片。"),
            ("batch[1, 0]", "(64, 64)", "读下轨的红色通道。"),
            ("batch[:, :, 32, 32]", "(2, 3)", "对照两轨中心位置的三个标准化颜色值。"),
        ],
        produced_by=["roi_crop"], consumed_by=["window_perception"], probe_id="v1_live_perception",
        extra_note="裁剪、预处理和拼批都在 WindowClassifierPerception.predict 中进行，管线将它们画成两个连续步骤。",
    ),
    _structure(
        "s_live_perception", LIVE, "双轨感知结果", "perc: PerceptionResult", "object",
        "对象分别记住上轨和下轨各自最可能的类别、置信度，以及全部四个类别的概率。",
        "upper / lower 各 1 个 LanePrediction，外加 inference_ms 与 detections",
        "PerceptionResult；类别编号 int、名称 str、概率 tuple[float, ...]、耗时 float",
        f"类别 {_V1_CLASSES}；单轨概率各在 [0, 1]，合计约 1；耗时以毫秒计。",
        axes=[
            _axis("轨道字段", "upper / lower", "2 个 LanePrediction", "按轨道取各自的预测。",
                  "perc.upper 读取上轨的结果。"),
            _axis("单轨字段", "class_id / class_name", "1 个类别", "分数最高项的编号与对应名字。",
                  "class_id 为 1 时，默认类名是 hit。", "class"),
            _axis("单轨字段", "confidence", "1 个 float", "概率表里最高的一项。",
                  "如果 hold 的概率最高且为 0.82，confidence 就是 0.82。"),
            _axis("单轨字段", "probabilities", "4 个 float", "这一轨对四个类别各有多确信。",
                  "perc.upper.probabilities[3] 是上轨为 hold 的概率。", "class"),
            _axis("字段", "inference_ms", "1 个 float", "本次感知耗时，包括裁剪、变换和前向等步骤。",
                  "3.0 表示耗时 3 毫秒。"),
            _axis("字段", "detections", "0 项（V1）", "给目标检测预留的列表。",
                  "V1 的 predict 会保留默认空列表。"),
        ],
        evolution=("模型原始得分", "(2, 4)", "规则控制器", "KeyActions",
                   "沿类别轴做 softmax，把每行封装成一条轨道预测；控制器结合预测、帧时间戳和跨帧状态作决策。"),
        slices=[
            ("perc.upper", "1 个 LanePrediction", "取上轨的整条预测记录。"),
            ("perc.lower.class_name", "Python str", "查下轨得分最高的类别名。"),
            ("perc.upper.probabilities[3]", "Python float", "只查上轨为 hold 的概率。"),
            ("perc.inference_ms", "Python float", "查看此次感知耗时（毫秒）。"),
        ],
        produced_by=["window_perception"], consumed_by=["v1_rule_controller"], probe_id="v1_live_perception",
    ),
    _structure(
        "s_live_key_actions", LIVE, "本帧按键指令集合", "actions: KeyActions", "object",
        "控制器把本帧要发出的动作装进一个列表；如果没有动作，列表就是空的。",
        "actions: list[KeyAction]，长度可变",
        "KeyActions；动作含 lane、key、action、duration_ms、reason",
        "轨道 upper 或 lower；动作 tap、press 或 release；tap 默认持续 28 ms。",
        axes=[
            _axis("列表字段", "actions", "0 条或多条", "存这一帧生成的每一条指令。",
                  "actions.actions[:1] 即使列表为空也能读取。"),
            _axis("指令字段", "lane / key", "1 条轨道和 1 个键", "说明要操作哪条轨道对应的键。",
                  "配置默认 upper 对应 f，lower 对应 j。"),
            _axis("指令字段", "action", "3 种动作之一", "tap 短按，press 按住，release 松开。",
                  "长按开始时会生成 press。"),
            _axis("指令字段", "duration_ms", "1 个 float", "短按保持多久，按下或松开指令保留默认 0。",
                  "28.0 表示短按保持 28 毫秒。"),
            _axis("指令字段", "reason", "1 个 str", "记录规则为何产出这条指令。",
                  "如 upper:hold_end 表示上轨长按结束。"),
        ],
        evolution=("双轨预测、帧时间戳和控制状态", "PerceptionResult + float + 轨道状态",
                   "键盘驱动执行", "0 条或多条键盘动作", "规则结合置信度、冷却与长按状态，决定发哪些动作。"),
        slices=[
            ("actions.actions[:1]", "长度 0 或 1 的 list[KeyAction]", "安全预览首条指令。"),
            ("actions.actions[0].action", "Python str", "列表非空时，读首条指令的动作类型。"),
            ("actions.actions[0].reason", "Python str", "列表非空时，查首条指令生成的原因。"),
        ],
        produced_by=["v1_rule_controller"], consumed_by=["input_driver"], probe_id="v1_live_controller",
    ),
]


_OVERVIEWS = {
    LAB1: {
        "summary": "先学会把截图变成卷积认识的布局，再用一组独立的数字样本练习怎样用梯度更新参数。",
        "storyline": [
            "看两张图的每个像素怎样存放红、绿、蓝。",
            "移动通道轴，并把像素缩放到 0 至 1。",
            "用数字样本算预测与误差，再沿计算图求梯度。",
            "更新参数、清梯度，重复直到直线接近目标。",
        ],
        "key_takeaways": ["换轴后同一像素仍在原来的位置。", "梯度会累加，更新一轮后要清掉旧梯度。"],
        "next_action": "先用一个像素对照换轴前后的值，再跟跑一次手写 SGD。",
    },
    LAB2: {
        "summary": "把衣物图拼成一批，让 MLP 给每张图打 10 个分；每轮练完再用留出的图评估。",
        "storyline": [
            "分开保存训练和验证样本，分别取样拼批。",
            "展平一张图的 784 个像素，算出 10 类原始得分。",
            "用真值算交叉熵，训练时据此更新参数。",
            "固定当前参数给验证集打分，对照训练与验证曲线。",
        ],
        "key_takeaways": [
            "图像和标签按批次索引一一配对。",
            "交叉熵直接读原始得分和类别编号。",
            "评估要切换模型模式并关闭求导图。",
        ],
        "next_action": "看一批 images 和 labels，再对照 train_one_epoch 与 evaluate 的参数更新步骤。",
    },
    LAB3: {
        "summary": "卷积在彩色图上寻找局部特征。每经过一段池化，地图更小，通道能表达的特征更多。",
        "storyline": [
            "把 RGB 图变成标准化的 (B, 3, 32, 32) 批次。",
            "沿三段卷积追踪 32→16→8→4 的空间尺寸。",
            "将每张小地图平均成一个数，再算十类得分。",
            "画出 Stage 1 的几个通道，观察响应出现在图上的哪里。",
        ],
        "key_takeaways": ["通道数由卷积决定，高宽减半来自池化。", "全局平均池化为每个通道保留一个汇总值。"],
        "next_action": "先手算每一级的输出形状，再用探针对照两个特征图和池化结果。",
    },
    TRAIN: {
        "summary": "从四个类别目录读取游戏切片，训练一个四分类 CNN，再按验证表现选出 best.pth。",
        "storyline": [
            "先记路径和标签，取到样本时才读图并变换。",
            "从训练集计数计算四类权重，给少见类别更高的损失权重。",
            "CNN 为每批切片打四个类别分，训练器逐批更新权重。",
            "用验证集统计 Macro-F1 和混淆矩阵，由外层脚本保存最佳模型。",
        ],
        "key_takeaways": ["类别顺序贯穿目录、标签、权重和得分列。", "混淆矩阵能指出哪些类经常互相认错。"],
        "next_action": "对照一批 images 与 targets，再挑混淆矩阵里一个错误格找对应的真实类与预测类。",
    },
    LIVE: {
        "summary": "每帧从游戏窗口裁出上下轨，两张切片一起分类，再把预测交给规则控制器。",
        "storyline": [
            "读整帧 BGR 画面与时间戳。",
            "裁剪两个判定窗，转 RGB、预处理并拼成两条输入。",
            "查看两条轨道各自的四类概率与置信度。",
            "结合前几帧的状态决定要不要短按、按住或松开。",
        ],
        "key_takeaways": ["批次第 0 项对应上轨，第 1 项对应下轨。", "同样的预测可能因冷却或长按状态产生不同动作。"],
        "next_action": "用 CPU 感知探针对照两块 ROI，再查看规则探针逐帧产生的动作。",
    },
}


_NODE_DETAILS = {
    "raw_nhwc_tensor": (
        "用随机字节模拟两张彩色切片，先看原始像素是怎么排列的。",
        "最外层选图片，最后一轴取同一像素的三个颜色值。",
        ["torch.randint(0, 256, ...)", "dtype=torch.uint8"],
    ),
    "preprocess_batch": (
        "把 RGB 挪到图像的高宽前面，将像素转成 0 至 1 的小数，并搬到目标设备。",
        "通道从轴 3 移到轴 1，像素的位置对应关系不变。",
        ["permute(0, 3, 1, 2)", "float()", "/ 255.0", "to(target_device)"],
    ),
    "linear_forward": (
        "每个输入乘同一个斜率，再加同一个偏置，得到一列预测。",
        "输入和输出各有 128 行；长度为 1 的偏置被加到每一行。",
        ["x_data @ w", "+ b"],
    ),
    "mse_loss": (
        "把每一行的预测与真值相减、平方，再平均成一个误差数。",
        "128 对预测与真值产生 128 个平方误差，mean 把它们合成一个标量。",
        ["y_pred - y_true", "** 2", "mean()"],
    ),
    "autograd_backward": (
        "从误差往回算，找出每个参数对误差的影响，把结果累加到对应梯度。",
        "一个损失值沿计算图反传，最终得到分别与 w、b 同形的梯度。",
        ["loss.backward()", "w.grad", "b.grad"],
    ),
    "sgd_step": (
        "让每个参数减去学习率乘梯度，再清掉本轮梯度，下一轮继续算。",
        "更新只改 w 和 b 的数值，两者的形状保持不变。",
        ["torch.no_grad()", "w -= lr * w.grad", ".grad.zero_()", "optimizer.step()"],
    ),
    "fashion_dataset": (
        "从 Fashion-MNIST 分别取出 6000 个训练索引和 1000 个验证索引。",
        "一个索引取回一张 (1, 28, 28) 的标准化灰度图和一个标签。",
        ["FashionMNIST", "Subset", "ToTensor", "Normalize"],
    ),
    "dataloader_batch": (
        "把图像和标签分别拼在一起。训练批次打乱样本，验证批次按原顺序取。",
        "图像新增批次轴，标签从单个整数变成长度为 B 的向量。",
        ["DataLoader(batch_size=64)", "shuffle=True / False", "default_collate"],
    ),
    "simple_mlp": (
        "把每张图展平，用全连接层和 ReLU 计算十个类别得分。",
        "每张图先变成 784 项，经过 256 项隐藏层后变成 10 项；批次轴保留。",
        ["Flatten()", "Linear(784, 256)", "ReLU() / Dropout(0.2)", "Linear(256, 10)"],
    ),
    "cross_entropy": (
        "用正确类别编号衡量每张图分得准不准，再求整批的平均惩罚。",
        "每张图的 10 个分数和 1 个标签给出一个惩罚，最后合成一个标量。",
        ["nn.CrossEntropyLoss()", "criterion(logits, y)"],
    ),
    "train_loop": (
        "用训练集练一轮，处理完每一批就改一次模型参数。",
        "每批损失与命中数按实际样本数累计，最后得到本轮的平均损失与准确率。",
        ["model.train()", "optimizer.zero_grad()", "loss.backward()", "optimizer.step()"],
    ),
    "eval_loop": (
        "用留出的验证集考一轮，关闭 Dropout、跳过求导，只记成绩。",
        "沿验证批次累计损失和命中数，输出整个验证集的平均损失与准确率。",
        ["model.eval()", "torch.inference_mode()", "loss.item()", "logits.argmax(dim=1)"],
    ),
    "cifar_transforms": (
        "把彩色图的像素转成三张颜色平面，按通道标准化后由加载器拼成批次。",
        "每张图高宽仍为 32×32；通道提前，拼批又新增最外面的 B 轴。",
        ["ColorJitter", "ToTensor", "Normalize", "DataLoader(batch_size=64)"],
    ),
    "conv_stage1": (
        "用卷积找出局部纹理，让每张彩色图变成 32 张更小的响应地图。",
        "卷积使通道从 3 变为 32，2×2 最大池化把高宽从 32 降到 16。",
        ["Conv2d(3, 32, ...)", "BatchNorm2d", "ReLU()", "MaxPool2d(2)"],
    ),
    "conv_stage2_3": (
        "用后续两级卷积组合已有特征，地图更小、特征通道更多。",
        "中间先到 (B, 64, 8, 8)，再到 (B, 128, 4, 4)，每级池化让高宽减半。",
        ["self.stage2", "self.stage3", "MaxPool2d(2)"],
    ),
    "adaptive_avg_pool": (
        "把每个通道整张 4×4 响应地图求平均，只留一个总体响应。",
        "批次和通道维保持不变；两个空间轴都从 4 缩到 1。",
        ["nn.AdaptiveAvgPool2d((1, 1))", "self.pool(...)"],
    ),
    "linear_head": (
        "把每张图的 128 个通道均值排成一行，算出 10 个类别分数。",
        "Flatten 折叠两个长为 1 的空间轴，Linear 把每行 128 项变成 10 项。",
        ["Flatten()", "Dropout(0.2)", "Linear(128, num_classes)"],
    ),
    "musedash_dataset": (
        "先按目录记下每张切片的文件路径和类别，取样时才读图。",
        "目录中的多个文件变成可索引的样本列表，同时记录每类数量。",
        ["_scan_samples()", "class_counts", "Image.open(...)", "__getitem__"],
    ),
    "v1_transforms": (
        "统一切片尺寸和像素范围，再交给加载器拼批；训练链可配置颜色和位置变化。",
        "单张由 PIL RGB 变成 (3, 64, 64) 浮点张量，拼批时新增 B 轴。",
        ["Resize((64, 64))", "ColorJitter / RandomAffine", "ToTensor()", "Normalize(...)"],
    ),
    "class_weights": (
        "计算四类各自的损失权重，少见类别的错误在损失里占更大的分量。",
        "4 个整数计数变成 4 个浮点权重，类别顺序不变。",
        ["torch.tensor(..., dtype=torch.float32)", "torch.pow", "weights[positive].mean()"],
    ),
    "simple_musedash_cnn": (
        "四级卷积组合切片中的特征，再给 empty、hit、gear、hold 各打一个分。",
        "高宽 64→32→16→8→4，得到 (B, 256, 4, 4)；池化和分类头得到 (B, 4)。",
        ["self.features(x)", "self.pool(feat)", "self.classifier(pooled)"],
    ),
    "trainer_amp_loop": (
        "逐批用得分与标签计算损失并更新模型。CUDA 路径可启用混合精度。",
        "逐批得分与标签产生一个损失，本轮最后汇总为 train_loss 和 train_acc。",
        ["optimizer.zero_grad(set_to_none=True)", "torch.amp.autocast", "backward()", "scaler.step / optimizer.step"],
    ),
    "checkpoint_eval": (
        "用本轮权重给验证切片打分，按混淆矩阵和 Macro-F1 看各类表现，交给外层脚本择优保存。",
        "每批预测编号和真值跨批累加，形成 4×4 计数表和标量指标。",
        ["model.eval()", "torch.inference_mode()", "compute_classification_metrics", "save_checkpoint"],
    ),
    "window_capture": (
        "获取游戏窗口的一帧画面，并记下用于计算冷却的单调时间戳。",
        "mss 的四通道画面去掉 Alpha，留下 BGR；时间戳单独返回。",
        ["CaptureProvider.grab()", "np.asarray(raw)[:, :, :3].copy()", "time.perf_counter()"],
    ),
    "roi_crop": (
        "只取上下轨的两个判定窗，再转色、缩放、标准化，拼成模型输入。",
        "两个 96×96 的 BGR 矩形分别变为 (3, 64, 64) 的 RGB 张量，再按轨道叠成一批。",
        ["ROIBox.crop", "crop_bgr[:, :, ::-1]", "build_eval_transform", "torch.stack(..., dim=0)"],
    ),
    "window_perception": (
        "一并判断两轨，再把每轨的类别、最大概率和完整概率表存成记录。",
        "两轨张量经过模型变成 (2, 4) 得分，沿类别轴算概率并拆成两条记录。",
        ["model(batch)", "torch.softmax(logits, dim=-1)", "_to_lane_prediction"],
    ),
    "v1_rule_controller": (
        "根据当前预测和先前的按键状态，判断这一帧是否需要产生按键动作。",
        "把两个轨道的预测和帧时间戳转成一个可能为空的指令列表。",
        ["V1RuleController.decide", "_confirmed_class", "KeyAction(...)"],
    ),
    "input_driver": (
        "把控制器给出的指令交给驱动，逐条执行短按、按下或松开。",
        "动作列表每一项指示一次操作；空列表代表本帧没有指令。",
        ["actions.is_empty()", "driver.execute(actions)"],
    ),
}


_NODE_LOCATIONS = {
    node_id: (pipeline["id"], lane["id"])
    for pipeline in _PIPELINES
    for lane in pipeline["lanes"]
    for node_id in lane["step_ids"]
}
_STRUCTURES_BY_ID = {structure["id"]: structure for structure in _STRUCTURES}


def _add_node_details(node: dict[str, Any], stage_id: str) -> dict[str, Any]:
    node_id = node["id"]
    pipeline_id, lane_id = _NODE_LOCATIONS[node_id]
    summary, changed_note, key_calls = _NODE_DETAILS[node_id]
    io = node["cards"]["io"]
    return {
        **node,
        "stage_id": stage_id,
        "progress_target": {
            "type": "lab_cell" if node["source_ref"]["file"].endswith(".ipynb")
            else "infrastructure" if stage_id == LIVE else "source_symbol",
            "file": node["source_ref"]["file"],
            "check": node["probe_id"] or node_id,
        },
        "pipeline_id": pipeline_id,
        "lane_id": lane_id,
        "plain_summary": summary,
        "shape_transform": {
            "before_label": io["input_type"],
            "before_shape": io["input_shape"],
            "after_label": io["output_type"],
            "after_shape": io["output_shape"],
            "changed_note": changed_note,
        },
        "structure_ids": [
            structure["id"] for structure in _STRUCTURES
            if node_id in structure["flow_links"]["produced_by"] or node_id in structure["flow_links"]["consumed_by"]
        ],
        "key_calls": key_calls,
    }


_NODES = [
    _add_node_details(node, stage_id)
    for stage_id, nodes in _GROUPS.items()
    for node in nodes
]
_NODES_BY_ID = {node["id"]: node for node in _NODES}
_EDGES = [edge for pipeline in _PIPELINES for edge in pipeline["edges"]]

_STAGES = [
    {
        "id": stage_id,
        "order": order,
        "title": title,
        "short_title": short_title,
        "subtitle": subtitle,
        "goal": goal,
        "files": files,
        "overview": _OVERVIEWS[stage_id],
        "pipeline_ids": [pipeline["id"] for pipeline in _PIPELINES if pipeline["stage_id"] == stage_id],
        "structure_ids": [structure["id"] for structure in _STRUCTURES if structure["stage_id"] == stage_id],
    }
    for order, (stage_id, title, short_title, subtitle, goal, files) in enumerate(_STAGE_ROWS, 1)
]


def get_catalog() -> dict[str, Any]:
    return deepcopy({
        "schema_version": 2,
        "stages": _STAGES,
        "pipelines": _PIPELINES,
        "nodes": _NODES,
        "edges": _EDGES,
        "structures": _STRUCTURES,
    })


def get_node(node_id: str) -> dict[str, Any] | None:
    return deepcopy(_NODES_BY_ID.get(node_id))


def get_structure(structure_id: str) -> dict[str, Any] | None:
    return deepcopy(_STRUCTURES_BY_ID.get(structure_id))

"""教学主轴、胶囊与只读代码引用。"""

LAB01 = "labs/01_tensor_and_autograd.ipynb"
LAB02 = "labs/02_mlp_mnist_pipeline.ipynb"
LAB03 = "labs/03_cnn_cifar10_visual.ipynb"
DATASET = "src/data/dataset.py"
TRANSFORMS = "src/data/transforms.py"
MODEL = "src/models/simple_cnn.py"
TRAINER = "src/engine/trainer.py"
EVALUATOR = "src/engine/evaluator.py"

LAB1 = "stage1_lab01"
LAB2 = "stage2_lab02"
LAB3 = "stage3_lab03"
TRAIN = "stage4_v1_train"
LIVE = "stage5_v1_live"


TASKS = {
    LAB1: "raw_nhwc_tensor preprocess_batch linear_forward mse_loss autograd_backward sgd_step".split(),
    LAB2: "fashion_dataset dataloader_batch simple_mlp cross_entropy train_loop eval_loop".split(),
    LAB3: "cifar_transforms conv_stage1 conv_stage2_3 adaptive_avg_pool linear_head".split(),
    TRAIN: "musedash_dataset v1_transforms simple_musedash_cnn class_weights trainer_amp_loop checkpoint_eval".split(),
    LIVE: "window_capture roi_crop window_perception v1_rule_controller input_driver".split(),
}

# 文件、符号、原始单元位置（学习者插入单元时按符号重新定位）。
SNIPPET_REGISTRY = {
    "lab01.preprocess": (LAB01, "preprocess_batch", 4),
    "lab01.manual_sgd": (LAB01, "x_data", 7),
    "lab01.optim_sgd": (LAB01, "optimizer", 10),
    "lab02.setup": (LAB02, "train_ds", 3),
    "lab02.loader": (LAB02, "train_loader", 5),
    "lab02.mlp": (LAB02, "SimpleMLP", 8),
    "lab02.train_call": (LAB02, "criterion", 11),
    "lab02.train_fn": (LAB02, "train_one_epoch", 11),
    "lab02.eval_fn": (LAB02, "evaluate", 11),
    "lab03.setup": (LAB03, "train_tf", 2),
    "lab03.cnn": (LAB03, "MiniCIFARCNN", 4),
    "lab03.loop": (LAB03, "criterion", 7),
    "v1.dataset_scan": (DATASET, "MuseDashWindowDataset._scan_samples", None),
    "v1.dataset_cls": (DATASET, "MuseDashWindowDataset", None),
    "v1.transforms": (TRANSFORMS, "build_train_transform", None),
    "v1.cnn": (MODEL, "SimpleMuseDashCNN", None),
    "v1.class_weights": (DATASET, "compute_class_weights", None),
    "v1.train_fn": (TRAINER, "train_one_epoch", None),
    "v1.eval_fn": (TRAINER, "evaluate_one_epoch", None),
}
for ref, (file, symbol, cell) in list(SNIPPET_REGISTRY.items()):
    solution = "solutions/" + file.removeprefix("src/").replace(".ipynb", "_solution.ipynb")
    SNIPPET_REGISTRY["sol." + ref] = (solution, symbol, cell)
SNIPPET_REGISTRY.update({
    "v1.train_loader": ("scripts/train.py", "run_training", None),
    "live.capture": ("src/io/screen_capture.py", "WindowScreenCapture.grab", None),
    "live.roi": (EVALUATOR, "WindowClassifierPerception._crop_to_tensor", None),
    "live.predict": (EVALUATOR, "WindowClassifierPerception.predict", None),
    "live.control": ("scripts/run_ai.py", "run_ai_loop", None),
})

ROLES = {key: dict(symbol=sym, label=label, semantic_color=sym in "BCHWK")
         for key, sym, label in zip("batch channel height width class feature scalar".split(),
                                    "B C H W K D ()".split(), "批次 通道 高 宽 类别 特征 标量".split(), strict=True)}
ORDER = "raw dataset transform batch forward logits loss backward step evaluate".split()
SLOTS = [dict(id=key, short=short, icon=icon, zone="prep" if i < 3 else "eval" if i == 9 else "loop")
         for i, (key, short, icon) in enumerate(zip(
             ORDER, "原图 数据集 预处理 批次 前向 得分 损失 反传 更新 验证".split(),
             "image-file database sliders layers cpu bar-chart target rotate-ccw arrow-up-circle check-circle".split(),
             strict=True))]
VIEWS = "image_raw dataset_sample transform_compare batch_stack flatten_mlp logits_bars loss_scalar grad_panel param_delta eval_branch".split()


def port(name, roles="", sizes=(), dtype="float32"):
    names = {v["symbol"]: k for k, v in ROLES.items()}
    return dict(name=name, dtype=dtype, dims=[[size, names[role]] for role, size in zip(roles, sizes, strict=True)])


def node(key, title, tasks, ref, view, shape, text, api, *, reuse=None, probe=None):
    file, symbol, _ = SNIPPET_REGISTRY[ref]
    sol = "sol." + ref if "sol." + ref in SNIPPET_REGISTRY else None
    inputs, outputs, changes = shape
    what, note, caption, hint, pitfall, cpp = text
    sig, param, desc, line = api
    return dict(node_id=key, title=title, progress_ids=tasks, reuse_note=reuse,
                L1_what=what, L2_shape=dict(inputs=inputs, outputs=outputs, changed_roles=changes.split(), note=note),
                L3_view=dict(kind=view, trace_key=None if probe else key.split(".")[1], probe_id=probe, caption=caption),
                L4_api=[dict(sig=sig, params=[[param, desc]], line=line, ref=sol or ref)],
                L5_code=dict(ref=ref, solution_ref=sol, file=file, symbol=symbol, todo_hint=hint),
                L6_tips=dict(pitfall=pitfall, cpp=cpp))


APIS = {
    "lab02": [
        ("FashionMNIST(root, train, download, transform)", "train", "True 选训练集，False 选测试集", 'train_full = datasets.FashionMNIST(root="./_lab_data", train=True, download=True, transform=tf)'),
        ("Subset(dataset, indices)", "indices", "只保留前 6000 个训练下标", "train_ds = Subset(train_full, range(6000))"),
        ("Normalize(mean, std)", "std", "减去均值后除以标准差", "tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])"),
        ("DataLoader(dataset, batch_size, shuffle)", "shuffle", "训练每轮重新打乱样本", "train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)"),
        ("nn.Flatten(start_dim=1)", "start_dim", "从第 1 维展开，保留批次", "nn.Flatten(),"),
        ("nn.Linear(in_features, out_features)", "out_features", "每张图输出十个得分", "nn.Linear(hidden_dim, 10),"),
        ("nn.CrossEntropyLoss(reduction='mean')", "reduction", "默认求整批平均损失", "criterion = nn.CrossEntropyLoss()"),
        ("Tensor.backward(gradient=None)", "gradient", "标量损失默认从 1 开始求导", "loss.backward()"),
        ("AdamW.step(closure=None)", "closure", "此处直接使用已算出的梯度", "optimizer.step()"),
        ("model.eval()", "model", "切换到验证模式，关闭随机丢弃", "model.eval()"),
    ],
    "lab03": [
        ("CIFAR10(root, train, download, transform)", "root", "本地数据目录", 'train_full = datasets.CIFAR10(root="./_lab_data", train=True, download=True, transform=train_tf)'),
        ("Subset(dataset, indices)", "indices", "只使用前 8000 张训练图", "train_loader = DataLoader(Subset(train_full, range(8000)), batch_size=64, shuffle=True)"),
        ("ColorJitter(brightness, contrast)", "brightness", "亮度因子在 0.8 到 1.2 间抽取", "transforms.ColorJitter(brightness=0.2, contrast=0.2),"),
        ("DataLoader(dataset, batch_size, shuffle)", "batch_size", "每批最多取 64 张", "train_loader = DataLoader(Subset(train_full, range(8000)), batch_size=64, shuffle=True)"),
        ("nn.AdaptiveAvgPool2d(output_size)", "output_size", "每个通道取一个空间平均值", "self.pool = nn.AdaptiveAvgPool2d((1, 1))"),
        ("nn.Linear(in_features, out_features)", "in_features", "池化后有 128 个特征", "nn.Linear(128, num_classes),"),
        ("criterion(input, target)", "target", "每张图的正确类别编号", "loss = criterion(logits, labels)"),
        ("Tensor.backward(gradient=None)", "gradient", "沿计算图把导数传回卷积层", "loss.backward()"),
        ("AdamW(params, lr, weight_decay)", "weight_decay", "独立于梯度的权重衰减系数", "optimizer = torch.optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-4)"),
        ("Tensor.argmax(dim)", "dim", "沿类别维选最高分的位置", "preds = cnn(imgs).argmax(dim=1)"),
    ],
    "v1": [
        ("sorted(iterable)", "iterable", "按路径排序，固定扫描顺序", "for file_path in sorted(cls_dir.iterdir()):"),
        ("Image.open(fp)", "fp", "从索引表取出对应图片路径", "with Image.open(img_path) as raw:"),
        ("Normalize(mean, std)", "mean", "按 RGB 顺序分别减去通道均值", "ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))"),
        ("DataLoader(dataset, batch_size, shuffle)", "dataset", "提供图像张量与类别编号", "train_loader = DataLoader("),
        ("nn.AdaptiveAvgPool2d(output_size)", "output_size", "把空间尺寸固定到 1×1", "self.pool = nn.AdaptiveAvgPool2d((1, 1))"),
        ("nn.Linear(in_features, out_features)", "out_features", "依次对应四种轨道状态", "nn.Linear(c4, num_classes),"),
        ("torch.pow(input, exponent)", "exponent", "默认取平方根，缓和类别差异", "weights[positive] = torch.pow(total / counts[positive], float(power))"),
        ("clip_grad_norm_(parameters, max_norm)", "max_norm", "超过 1 时按比例缩小梯度", "nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)"),
        ("AdamW.step(closure=None)", "closure", "CPU 路径直接用裁剪后的梯度", "optimizer.step()"),
        ("Tensor.max(dim)", "dim", "按类别取最大概率及预测编号", "confs, preds = probs.max(dim=1)"),
    ],
}

def stage(key, task_group, label, subtitle, classes, english, epochs, batches, last, refs, mapping):
    gray, game = key == "lab02", key == "v1"
    k, c, h = len(classes), 1 if gray else 3, 28 if gray else 64 if game else 32
    d = 256 if gray or game else 128
    raw = port("raw", "HW", (h,h), "uint8") if gray else port("raw", "HWC", (96 if game else h,)*2+(3,), "uint8")
    index, target = [port(name, dtype="int64") for name in ("index", "label")]
    image = port("image", "CHW", (c,h,h))
    x = port("images", "BCHW", (64,c,h,h))
    y = port("labels", "B", (64,), "int64")
    hidden = port("hidden" if gray else "pooled", "BD" if gray else "BCHW", (64,d) if gray else (64,d,1,1))
    logits = port("logits", "BK", (64,k))
    loss = port("loss")
    def weight(name):
        return port(name, "DD", (256,784)) if gray else port(name, "CCHW", (32,3,3,3))
    shapes = [
        ([], [raw], "height width" if gray else "height width channel"),
        ([index], [raw, target], "height width" if gray else "height width channel"),
        ([raw], [image], "channel height width" if game else "channel"),
        ([image,target], [x,y], "batch"),
        ([x], [port("flat", "BD", (64,784)), hidden] if gray else [hidden], "channel height width feature" if gray else "channel height width"),
        ([hidden], [logits], "feature class" if gray else "channel height width class"),
        ([logits,y], [loss], "batch class scalar"),
        ([loss], [weight("weight.grad")], "feature" if gray else "channel height width"),
        ([weight("weight"), weight("weight.grad")], [weight("updated")], ""),
        ([x,y], [port("accuracy")] + ([port("macro_f1")] if game else []), "batch scalar"),
    ]
    dataset = "Fashion-MNIST" if gray else "判定窗切片" if game else "CIFAR-10"
    model = "SimpleMLP" if gray else "SimpleMuseDashCNN" if game else "MiniCIFARCNN"
    titles = [dataset+" 原图", "按下标取样", "像素变换", "组装一个批次", model+" 前向传播",
              "分类头的原始得分", "加权交叉熵" if game else "交叉熵损失", "反向传播", "AdamW 更新", "独立验证批"]
    text = [
        ("数据集里的一张图：28 × 28 个整数，每个数是一个像素的亮度。" if gray else
         f"{dataset}里的一张图：每个像素存红、绿、蓝三个整数。",
         "每个格子只存一个亮度值，范围为 0 到 255。" if gray else "每个像素按红、绿、蓝顺序保存三个整数。",
         "移动指针，查看像素坐标与原始数值", "核对训练目录与类别子目录。" if game else "找到训练集的读取位置。",
         "彩色图像的通道顺序决定颜色，读取时先核对 RGB。" if not gray else "黑色对应 0，白色对应 255。此时还没有批次维。",
         "像逐行读取 unsigned char 数组，每个元素占一个字节。"),
        ("用一个下标找出一张图和它的正确类别。",
         "这里展示变换前的图，取样返回时已应用预处理。", "对照类别表，看看标签编号代表什么",
         "检查取样下标和标签是否一一对应。", "标签是类别编号。样本下标只标记它在数据集中的位置。",
         "像 vector 的 operator[]，返回图像和整数构成的 pair。"),
        ("把灰度值除以 255，再以 0.5 为中心缩放。" if gray else "对训练图做随机增强，再按颜色通道分别标准化。",
         "补出一个灰度通道，像素变为 −1 到 1 的浮点数。" if gray else
         ("先缩放到 64×64，再把通道移到最前。" if game else "把末尾的三个颜色通道移到最前。"),
         "比较原始图与变换预览，观察像素分布", "对照训练和验证使用的变换。",
         "除以 255 只做一次，重复缩放会让亮度挤在一起。" if gray else "验证时去掉随机增强，保留训练时的标准化参数。",
         "相当于逐通道计算 (float(pixel)/255 - mean) / std。"),
        ("把 64 张图摞成一批，同时收集各自的标签。", "图像和标签都在最前面多出批次维 B。",
         "高亮图和另外 63 张图共同参与训练", "训练打乱顺序，验证保持固定顺序。",
         "最后一批可能不足 64 张。统计准确率要按实际样本数计算。",
         "像把一组大小相同的数组按顺序写入连续缓冲区。"),
        ("把每张图展平，再让隐藏层组合像素特征。" if gray else "卷积提取局部特征，池化逐级缩小特征图。",
         "每张图从 784 个像素变为 256 个隐藏激活。" if gray else f"空间边长逐次减半，最后每张图留下 {d} 个通道均值。",
         "展平后的像素和随机丢弃前的激活" if gray else "每级前四个通道与全局平均池化结果",
         "核对输入尺寸、层的先后顺序与返回值。",
         "展平要保留批次维，避免把不同图片连成一条向量。" if gray else "各通道预览分别缩放亮度，不能直接用亮度比较激活大小。",
         "像把数组改成每行一张图的矩阵，再做矩阵乘法。" if gray else "像用小矩阵滑过图像，每到一处就计算一次点积。"),
        (f"分类头把图像特征转换成 {k} 个类别得分。", f"每张图从 {d} 个特征得到 {k} 个分数，批次大小不变。",
         "最高分对应预测类别，切换概率看相对差距", "核对最后一个线性层的输出维度。",
         "原始得分可以为负，交给交叉熵前无需自己做 Softmax。", "像为每个类别各做一次内积并加上偏置。"),
        ("让少见类别在整批损失中占更大权重。" if game else "正确类别的预测概率越低，交叉熵给出的惩罚越大。",
         "每张图得到一个损失，再归约成一个标量。", "对照均匀猜测基线，区分单图与整批损失",
         "检查类别计数和权重顺序。" if game else "检查传入的得分和整数标签。",
         "加权平均的分母是本批标签对应的权重之和。" if game else "标签应为一维整数张量，每个元素都是类别下标。",
         "像先逐行取正确类的负对数概率，再用累加器求平均。"),
        ("清空旧梯度，再沿计算图求损失对各参数的导数。", "每个参数都有一份与它同形状的梯度，这里看首层。",
         "各层梯度大小与整批损失对首层权重的导数", "核对清梯度、反传和更新的先后顺序。",
         "热力图反映整批样本的影响，不能当成单张图的重要性图。",
         "像给每个参数配一个累加器，下一批开始前要清空。"),
        ("AdamW 根据梯度和历史统计量调整模型参数。", "更新只改变数值，参数矩阵的尺寸不变。",
         "固定同一批图和随机掩码，比较更新前后的损失", "确认反传完成后只更新一次。",
         "单步损失可能上升，判断训练效果还需要观察多轮验证结果。",
         "像通过引用原地修改数组，优化器还保存每个元素的历史状态。"),
        ("换一批验证图，检查模型面对新样本时的表现。", "按图取最高分的类别，再汇总为整批指标。",
         "验证首图预测与整批指标，核对模型有无改变", "检查验证模式和禁用梯度是否同时生效。",
         "eval() 改变随机丢弃等层的行为，禁用求导还需要 inference_mode()。",
         "像用只读参数跑一遍测试集，单独累计正确次数。"),
    ]
    bindings = {}
    for i, (slot, ref, indices) in enumerate(zip(ORDER, refs.split(), mapping, strict=True)):
        reuse = "本阶段训练与验证循环由仓库提供，核心五步与 Lab 02 完全一致。" if key=="lab03" and i>=6 else None
        bindings[slot] = node(key+"."+slot, titles[i], [TASKS[task_group][j] for j in indices], key+"."+ref,
                              "fmap_strip" if i==4 and not gray else VIEWS[i], shapes[i], text[i], APIS[key][i], reuse=reuse)
    return dict(id=key, label=label, short_label=label.split(" ·")[0], subtitle=subtitle, classes=classes,
                classes_en=english.split(), default_seed=42, batch_size=64, epochs=epochs, expected_batches=batches,
                last_batch_size=last, loop_label_template="× 每轮 {batches} 个 batch / × {epochs} 个 epoch",
                task_ids=TASKS[task_group], bindings=bindings)


STAGES = [
    stage("lab02",LAB2,"Lab 02 · MLP","Fashion-MNIST 28×28 灰度 10 分类",
          ["T 恤","裤子","套头衫","连衣裙","外套","凉鞋","衬衫","运动鞋","包","短靴"],
          "T-shirt Trouser Pullover Dress Coat Sandal Shirt Sneaker Bag Boot",5,94,48,
          "setup setup setup loader mlp mlp train_call train_fn train_fn eval_fn",
          [[],[0],[],[1],[2],[2],[3],[4],[4],[5]]),
    stage("lab03",LAB3,"Lab 03 · CNN","CIFAR-10 32×32 彩色 10 分类",
          "飞机 汽车 鸟 猫 鹿 狗 青蛙 马 船 卡车".split(),
          "Airplane Automobile Bird Cat Deer Dog Frog Horse Ship Truck",6,125,64,
          "setup setup setup setup cnn cnn loop loop loop loop",
          [[],[],[0],[],[1,2,3],[4],[],[],[],[]]),
    stage("v1",TRAIN,"V1 · 实机训练","判定窗 64×64 彩色 4 分类",
          "empty hit gear hold".split(),"empty hit gear hold",30,None,None,
          "dataset_scan dataset_cls transforms train_loader cnn cnn class_weights train_fn train_fn eval_fn",
          [[],[0],[1],[],[2],[2],[3],[4],[4],[5]]),
]

def capsule_node(i, key, short, icon, ref, shape, text, api):
    live = i >= 6
    tasks = TASKS[LIVE][i-6:i-5] if live else TASKS[LAB1][i:i+1]
    if i == 9:
        tasks = TASKS[LIVE][-2:]
    probe = ("lab01_preprocess" if i<2 else "lab01_autograd" if i<6 else
             "v1_live_perception" if i<9 else "v1_live_controller")
    result = node(("live." if live else "pre.")+key, short, tasks, ref, "probe_view", shape, text, api, probe=probe)
    return dict(result, short=short, icon=icon)


raw = port("raw_batch","BHWC",(2,96,96,3),"uint8")
x = port("x_data","BD",(128,1))
pred = port("y_pred","BD",(128,1))
loss = port("loss")
w = port("w","DD",(1,1))
grad = port("w.grad","DD",(1,1))
frame = port("frame_bgr","HWC",(720,1280,3),"uint8")
roi = port("roi_batch","BCHW",(2,3,64,64))
probs = port("probabilities","BK",(2,4))
NODES = [
    capsule_node(0,"raw_nhwc","原像素","grid","lab01.preprocess",([],[raw],"batch height width channel"),
        ("观察两张彩色图如何组成四维数组。","最末维依次保存红、绿、蓝三个分量。","独立样例 · 两张 RGB 图",
         "从最后一维读取同一像素的三个值。","整数采样上界不包含 256。","相当于 unsigned char pixels[2][96][96][3]。"),
        ("torch.randint(low, high, size, dtype)", "high","不包含上界","raw_batch = torch.randint(0, 256, size=(2, 96, 96, 3), dtype=torch.uint8)")),
    capsule_node(1,"preprocess","转布局","layers","lab01.preprocess",([raw],[port("x_ready","BCHW",(2,3,96,96))],"channel height width"),
        ("把颜色通道移到批次后面，再缩放像素。","高和宽的顺序保持不变。","独立样例 · 对照通道位置",
         "用非正方形小图验证坐标。","直接 reshape 会让颜色和像素错位。","像改变多维数组索引的步长，底层数据可以共享。"),
        ("Tensor.permute(*dims)","dims","按新顺序列出原维度编号","return (raw_nhwc.permute(0, 3, 1, 2).float() / 255.0).to(target_device)")),
    capsule_node(2,"linear_forward","线性前向","cpu","lab01.manual_sgd",([x,w],[pred],""),
        ("用当前斜率和截距预测每个点的纵坐标。","128 行输入分别产生一个预测。","独立样例 · 一次直线拟合",
         "先算矩阵乘法，再加偏置。","偏置会自动广播到每一行。","像循环计算 y[i] = w*x[i]+b。"),
        ("x_data @ w + b","w","待学习的斜率矩阵","y_pred = x_data @ w + b")),
    capsule_node(3,"mse_loss","均方误差","target","lab01.manual_sgd",([pred,port("y_true","BD",(128,1))],[loss],"batch feature scalar"),
        ("将每个预测误差平方后求平均。","128 个误差合并成一个数。","独立样例 · 拟合误差",
         "检查预测和目标的形状完全相同。","列向量减一维数组可能广播成方阵。","像累加误差平方后除以样本数。"),
        ("Tensor.mean(dim=None)","dim","省略时对全部元素取平均","loss = ((y_pred - y_true) ** 2).mean()")),
    capsule_node(4,"autograd_backward","反向求导","rotate-ccw","lab01.manual_sgd",([loss],[grad,port("b.grad","D",(1,))],"feature"),
        ("自动计算斜率和截距分别怎样影响误差。","每个待学习参数都有同形状的导数。","独立样例 · 参数更新前的梯度",
         "在反传后检查 w.grad 和 b.grad。","重复求导会累加到原有梯度。","像按相反顺序遍历表达式树，逐层应用链式法则。"),
        ("Tensor.backward(gradient=None)","gradient","标量默认传入单位梯度","loss.backward()")),
    capsule_node(5,"sgd_step","参数更新","arrow-up-circle","lab01.optim_sgd",([w,grad],[port("updated","DD",(1,1))],""),
        ("沿梯度反方向移动一小步，重新拟合直线。","更新后斜率仍只有一个元素。","独立样例 · 对照更新前后的参数",
         "对照手写减法和优化器更新。","步长过大会越过最低点。","像原地执行 w -= lr * grad。"),
        ("torch.optim.SGD(params, lr)","lr","每步沿负梯度移动的比例","optimizer = torch.optim.SGD(model.parameters(), lr=0.05)")),
    capsule_node(6,"capture","截屏","image-file","live.capture",([],[frame],"height width channel"),
        ("从一帧模拟画面认识截屏返回的数据。","示例帧的颜色顺序是蓝、绿、红。","独立样例 · 合成画面，不读取屏幕",
         "查看返回的图像和时间戳。","实际窗口大小可能与示例不同。","像拿到一块按行排列的像素缓冲区。"),
        ("mss.grab(monitor)","monitor","指定窗口的像素区域","raw = self._sct.grab(self._region.to_mss_monitor())")),
    capsule_node(7,"roi","ROI","grid","live.roi",([frame],[roi],"batch channel height width"),
        ("裁出上下两轨判定窗，转成模型输入。","两张切片各自缩放后组成大小为 2 的批。","独立样例 · 两轨切片",
         "核对裁剪和颜色通道翻转的顺序。","先按原帧坐标裁剪，再缩放切片。","像给图像矩阵指定两个矩形子区域。"),
        ("roi.crop(frame_bgr)","frame_bgr","保留原始分辨率的输入帧","crop_bgr = roi.crop(frame_bgr)")),
    capsule_node(8,"predict","推理","cpu","live.predict",([roi],[probs],"channel height width class"),
        ("一次前向计算两条轨道各自的类别概率。","每条轨道有四个候选类别。","独立样例 · 每行概率之和为 1",
         "检查上下轨的批内顺序。","沿最后一维归一化，避免混合不同轨道。","像并排处理两条记录，每条返回四个浮点数。"),
        ("torch.softmax(input, dim)","dim","最后一维对应类别","probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()")),
    capsule_node(9,"control","控制","check-circle","live.control",([probs],[],""),
        ("控制器结合预测与历史状态决定动作。","两条轨道的预测变为数量可变的动作列表。","独立样例 · 只演示决策，不发键",
         "沿时间戳查看连续帧如何影响决策。","单帧最高概率不足以决定是否重复触发。","像保存上一帧状态的有限状态机。"),
        ("controller.decide(perc, ts_ms)","ts_ms","帧时间戳，单位毫秒","actions = controller.decide(perc, ts_ms)")),
]

COURSE = dict(schema_version=3, dim_roles=ROLES, slots=SLOTS,
    topology={"main_order":ORDER[:-1], "loop":{"from":"step","to":"batch"},
              "eval_branch":{"from":"step","to":"evaluate","badge":"model.eval() + inference_mode()"}},
    stages=STAGES, capsules=[
        dict(id="pre",side="left",label="前置原理 · Lab 01",short_label="Lab 01", tracks=[
            dict(id="pre_layout",title="张量布局",loop=None,nodes=NODES[:2]),
            dict(id="pre_autograd",title="Autograd 闭环",nodes=NODES[2:6],
                 loop={"from":"pre.sgd_step","to":"pre.linear_forward","label":"× 200 步梯度下降"})]),
        dict(id="live",side="right",label="训练之后 · 实机推理",short_label="实机推理",tracks=[
            dict(id="live_loop",title="逐帧推理与控制",nodes=NODES[6:],
                 loop={"from":"live.control","to":"live.capture","label":"× 60 FPS 逐帧循环"})])])

"""教学主轴、胶囊与只读代码引用。"""

import ast
from pathlib import Path
import re

from .sources import FILES, index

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

ROLES = {key: dict(symbol=sym, label=label, semantic_color=sym in "BCHWK")
         for key, sym, label in zip("batch channel height width class feature scalar".split(),
                                    "B C H W K D ()".split(), "批次 通道 高 宽 类别 特征 标量".split(), strict=True)}
ORDER = "raw dataset transform batch forward logits loss backward step evaluate".split()
VIEWS = "image_raw dataset_sample transform_compare batch_stack flatten_mlp logits_bars loss_scalar grad_panel param_delta eval_branch".split()


def port(name, roles="", sizes=(), dtype="float32"):
    names = {v["symbol"]: k for k, v in ROLES.items()}
    return dict(name=name, dtype=dtype, dims=[[size, names[role]] for role, size in zip(roles, sizes, strict=True)])


CAPSULES = [{'id': 'lab01',
  'side': 'left',
  'short_label': 'Lab 01 原理',
  'title': '前置原理 · 张量与自动求导',
  'questions': [{'id': 'layout',
                 'short': '像素换轴',
                 'question': '像素为何要换轴？',
                 'doc': 'layout',
                 'probe_id': 'lab01_preprocess',
                 'frame': 'layout'},
                {'id': 'fit',
                 'short': '一步训练',
                 'question': '预测为何全 0、梯度 −9.48 怎么来的？',
                 'doc': 'fit',
                 'probe_id': 'lab01_autograd',
                 'frame': 'fit'},
                {'id': 'accumulate',
                 'short': '梯度累加',
                 'question': '为什么第二次反传变成 6？',
                 'doc': 'accumulate',
                 'probe_id': 'lab01_autograd',
                 'frame': 'accumulate'}],
  'documents': [{'id': 'layout', 'title': 'lab01_layout.py'},
                {'id': 'fit', 'title': 'lab01_autograd.py'},
                {'id': 'accumulate', 'title': 'lab01_accumulate.py'}],
  'symbols': {}},
 {'id': 'live',
  'side': 'right',
  'short_label': '实机推理',
  'title': '训练之后 · 实机推理与控制',
  'questions': [{'id': 'perception',
                 'short': '双轨推理',
                 'question': '一帧画面怎么变两行得分？',
                 'doc': 'evaluator',
                 'probe_id': 'v1_live_perception',
                 'frame': 'lanes'},
                {'id': 'controller',
                 'short': '规则控制',
                 'question': '持续看到 hold 会每帧连按吗？',
                 'doc': 'controller',
                 'probe_id': 'v1_live_controller',
                 'frame': 'timeline'}],
  'documents': [{'id': 'evaluator', 'title': 'src/engine/evaluator.py'},
                {'id': 'controller', 'title': 'src/controller/v1_rule_controller.py'}],
  'symbols': {}}]

APIS = {'torch.nn.CrossEntropyLoss': {'sig': "nn.CrossEntropyLoss(weight=None, reduction='mean')",
                               'params': [{'name': 'input (logits)',
                                           'desc': '形状 [B, K] 的原始未归一化得分',
                                           'used_in': ['lab02', 'lab03', 'v1']},
                                          {'name': 'target (labels)',
                                           'desc': '形状 [B] 的 int64 类别编号',
                                           'used_in': ['lab02', 'lab03', 'v1']},
                                          {'name': 'weight', 'desc': '各类损失权重，用于缓解类别不平衡', 'used_in': ['v1']},
                                          {'name': 'reduction', 'desc': "默认 'mean'，对整批求平均标量", 'used_in': []}],
                               'pitfalls': [{'wrong': '先把 logits 做 softmax 再传进去',
                                             'why': '交叉熵内部已含 log_softmax，重复计算会扭曲梯度。'},
                                            {'wrong': '把 labels 写成 float32 或 [B, 1]',
                                             'why': '要求一维 int64 类号 [B]，否则直接报类型或维度错。'}]}}

ALL = ["lab02", "lab03", "v1"]


def _api(key, sig, params, wrong, why):
    APIS[key] = dict(sig=sig, params=[dict(name=name, desc=desc, used_in=used)
                                     for name, desc, used in params],
                     pitfalls=[dict(wrong=wrong, why=why)])


_api("torch.optim.AdamW", "AdamW(params, lr=1e-3, weight_decay=0.01)",
     [("params", "把模型中需要更新的参数交给优化器。", ALL),
      ("lr", "控制每次更新走多远。", ALL),
      ("weight_decay", "单独衰减权重，后两阶段改用 0.0001。", ALL[1:])],
     "每一批都新建优化器", "前几批积累的动量会丢失。")
_api("torch.utils.data.DataLoader", "DataLoader(dataset, batch_size, shuffle)",
     [("dataset", "按下标取单个样本。", ALL), ("batch_size", "每批最多 64 张。", ALL),
      ("shuffle", "训练打乱，验证保持原顺序。", ALL)],
     "写死每批有 64 张图", "末批可能更小，统计时会多算。")
_api("torchvision.transforms.Normalize", "Normalize(mean, std)",
     [("mean", "每个通道先减去各自的均值。", ALL), ("std", "再除以各自的标准差。", ALL)],
     "直接传入原始图片", "先用 ToTensor 把像素变成浮点张量。")
_api("torch.nn.Linear", "nn.Linear(in_features, out_features)",
     [("in_features", "输入最后一维的长度。", ALL), ("out_features", "每个样本输出多少个数。", ALL)],
     "把批大小当成特征数", "输入宽度和权重矩阵对不上。")
_api("torch.nn.Conv2d", "nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)",
     [("in_channels", "输入特征图的通道数。", ALL[1:]), ("out_channels", "要学习多少组卷积核。", ALL[1:]),
      ("kernel_size", "每次观察的邻域大小。", ALL[1:])],
     "把图片宽度当成输入通道数", "彩色图片的输入通道应为 3。")
_api("torch.Tensor.backward", "loss.backward()", [], "先调用 loss.item()", "转成普通数字后就不能沿图求导了。")
_api("torch.optim.Optimizer.zero_grad", "optimizer.zero_grad(set_to_none=True)", [],
     "把清零放在反传和更新之间", "优化器会读不到刚算出的梯度。")
_api("torch.optim.Optimizer.step", "optimizer.step()", [], "只反传不更新", "参数还停在原来的位置。")
_api("torch.inference_mode", "torch.inference_mode()", [], "只调用 model.eval()", "模型虽切到验证模式，仍会记录求导过程。")

# 每行左侧的名字共用同一条说明，作用域差异在建卡时处理。
_NOTES = """
argparse 解析命令行选项，让你能选择快速试跑。
Path 把目录和文件名拼成当前系统可用的路径。
torch 提供张量运算、自动求导和优化器。
nn 从这里取出网络层和损失函数。
DataLoader 分批取样，把同一批的图像和标签分别叠起来。
Subset 只保留指定下标，原数据仍在原处。
datasets 从本地读取图像和对应类别。
transforms 把图像处理步骤组合成模型需要的输入。
SimpleMLP 先把图片展平，再用两层全连接网络给十类打分。
__init__ 创建对象时设置参数，模型在这里注册各层。
self 指向当前对象，其他方法可以复用它保存的状态。
hidden_dim 隐藏层为每张图保留的特征数，默认 256。
dropout 训练时随机置零的比例，验证时保留全部特征。
net 按定义的顺序把输入依次交给各层。
Sequential 把多层串起来，上一层的输出就是下一层的输入。
Flatten 保留批次轴，把每张图剩下的维度展成一行。
Linear 对每行特征做一次线性变换并加上偏置。
ReLU 保留正数，把负数置零。
Dropout 训练时随机遮住部分特征，减少对单个特征的依赖。
forward 定义输入走过哪些层，调用模型时会自动进入这里。
x 输入这一层的图像或特征，首维是批大小。
train_one_epoch 遍历一轮训练集，每批更新一次模型。
model cnn 保存各层参数，把一批图像变成每类的原始得分。
loader 按批提供图像和类别编号，循环结束就走完了一轮。
criterion 对照原始得分和正确类号，计算交叉熵。
optimizer 跨批保存动量和步数，根据梯度调整参数。
device 决定模型和张量放在处理器还是显卡上。
train 切到训练模式，启用随机丢弃和批归一化统计更新。
total_loss 累加各批平均损失乘以实际张数的结果。
correct tr_correct val_correct 累加猜对的图片数，最后除以看过的总张数。
total tr_total val_total 累加已处理的图片数，末批按实际张数算。
images imgs 把这一批图像按通道排好，送进模型。
labels targets 每张图对应一个正确的类别编号。
to 把模型或张量移到指定设备，张量要接住返回值。
zero_grad 清掉上一批梯度，让这批从头计算。
logits 每行对应一张图，每列是一个类别的原始得分。
loss 整批的平均交叉熵，保留计算图供反传使用。
backward 从损失沿计算图反向求导，把梯度累加到参数上。
step 根据本批梯度和过去的动量更新模型参数。
bs batch_size 从当前批次读取实际张数，末批也能算对。
size 读取指定轴的长度，轴 0 表示这一批有多少张图。
item 把单元素张量取成普通数字，用于统计和打印。
argmax 找出每行最高分所在的列，作为预测类号。
sum 把各项相加，布尔值相加就能数出命中次数。
evaluate evaluate_one_epoch 用独立验证集检查效果，保持参数不变。
eval 切到验证模式，关闭随机丢弃并使用已保存的统计量。
inference_mode 验证时停止记录求导过程，节省内存。
main 把准备数据、建模和每轮训练验证连起来。
argv 传入命令行选项，省略时读取启动脚本时的参数。
parser ArgumentParser 收集并解析脚本能接受的命令行选项。
add_argument 注册快速试跑开关。
smoke 只跑一轮小样本，先检查训练流程能否跑通。
parse_args 读取命令行选项并检查格式。
root 本地数据目录，脚本从这里读取训练集和验证集。
__file__ 当前脚本的位置，用它找到项目里的数据目录。
resolve 把相对路径换成完整路径。
manual_seed set_seed 固定随机起点，方便重复实验。
is_available 检查当前环境能否使用显卡。
tf 训练和验证共用相同的灰度图变换。
Compose 按列表顺序对每张图执行变换。
ToTensor 将字节像素除以 255，并把通道轴移到最前。
Normalize 各通道分别减均值、除以标准差。
train_full 包含全部训练样本，随后只取前一部分练习。
val_full 从测试划分中取出单独的验证样本。
FashionMNIST 读取衣物灰度图和对应的十类标签。
train_ds 提供训练图像和标签，每个下标对应一对样本。
val_ds 只供验证取样，不用于更新模型。
train_loader 每轮打乱训练集，再分成最多 64 张一批。
val_loader 按固定顺序分批读取验证集，方便复查错例。
CrossEntropyLoss 把原始得分和正确类号换算成一个损失。
AdamW 用动量和自适应步长更新参数，另做权重衰减。
parameters 遍历模型注册的参数，交给优化器或梯度裁剪。
history 每轮追加一次指标，便于回看训练和验证的变化。
epoch 当前轮次，一轮要遍历完整个训练子集。
tr_loss 一轮训练中每张图片的平均损失。
tr_acc 一轮中猜对的训练图片占比。
val_loss 验证集上每张图的平均交叉熵。
val_acc 验证集上预测正确的图片占比。
append 把新结果追加到列表尾部，保留前面的记录。
_conv_block ConvBlock block 卷积提取特征，归一化和激活后再池化减半宽高。
in_c in_channels 这一层接收的通道数，必须和上一层输出一致。
out_c out_channels 卷积产生的特征图张数，也就是输出通道数。
Conv2d 在局部邻域共享一组权重，寻找重复出现的图案。
BatchNorm2d 训练时按通道统计并归一化，验证时复用历史统计。
MaxPool2d 每个小区域取最大值，这里让宽高各减半。
MiniCIFARCNN 三级卷积逐步压缩空间，最后输出十类得分。
num_classes 分类头输出的列数，每列对应一类。
stage1 将彩色图变成 32 张 16×16 的特征图。
stage2 把通道增至 64，宽高各缩到 8。
stage3 产出 128 张 4×4 的特征图。
pool AdaptiveAvgPool2d 每个通道取空间平均值，得到一个数。
head classifier 把每张图的通道特征映射到各类得分。
train_tf 训练时随机改变外观，再转换并归一化。
ColorJitter 随机改变亮度、对比度等，让模型适应光照变化。
eval_tf 验证时只做确定的变换，同一张图每次处理结果一致。
CIFAR10 从本地读取十类 32×32 彩色图。
preds 每张图得分最高的类别编号。
run_training 根据配置组装数据、模型和优化器，逐轮训练并保存。
cfg 保存运行参数，按名字取出当前需要的配置。
Any 标注这里能接收不同类型的值。
use_solution 决定训练脚本从哪组模块取出训练组件。
resume 是否从上次保存的轮次和参数继续训练。
device_override 手动指定计算设备，留空时自动选择。
sync_dir 训练结果的额外备份目录。
get 按键读取配置，找不到时可使用默认值。
mods _load_training_modules 用名字查找数据、模型和训练函数的入口。
gpu_name get_device_name 记录本轮使用的显卡名称。
data_cfg 管理数据目录、图像大小和批大小。
aug_cfg 保存训练时各项随机增强的强度。
model_cfg 指定网络结构、通道数和丢弃比例。
train_cfg 管理轮数、学习率、优化器和梯度裁剪。
ckpt_cfg 指定断点保存位置和最佳模型的评判指标。
log_cfg 设置训练记录的保存方式。
image_size 把不同大小的切片统一缩放到这个边长。
class_names CLASS_NAMES 类别顺序决定标签编号和输出列的对应关系。
output_dir mkdir 准备保存模型断点和评估结果的目录。
num_workers 决定后台用多少个进程读取图片。
pin_memory 在使用显卡时加快从主机传送数据。
param_count 统计整张网络需要保存多少个参数元素。
p 当前遍历到的一组模型参数。
numel 计算张量里一共有多少个元素。
class_weights 给少见类别更大的损失权重，减轻样本不均衡。
tolist 把张量转成普通列表，方便记录或逐项处理。
opt_name lower strip 统一名称的格式，方便匹配配置选项。
lr current_lr 控制参数每次更新的步长。
wd 让权重在更新时适当收缩。
SGD 用梯度和可选的动量调整参数。
Adam 根据梯度的一阶和二阶统计量调整步长。
epochs 计划遍历完整训练集的次数。
sched_name scheduler CosineAnnealingLR 按余弦曲线调整下一轮的学习率。
use_amp amp_enabled 只有使用显卡且配置允许时才启用混合精度。
scaler GradScaler 放大损失以减少小梯度丢失，更新前再还原。
start_epoch 从头训练时为 1，恢复时接着上次的轮次。
best_metric 目前最好的验证得分，刷新时保存最佳模型。
monitor_key 用来判断模型是否进步的指标，默认取宏平均 F1。
resume_target load_checkpoint 读取上次保存的模型参数、优化器和轮次。
exists 检查指定的文件或目录是否存在。
meta 保存恢复训练所需的轮次和历史最佳分数。
logger ExperimentLogger 按轮次记录指标和图像。
best_ckpt_path 最佳验证成绩对应的模型文件。
last_ckpt_path 最近一轮的断点，下次可以从这里继续。
cm_path plot_confusion_matrix 记录各真实类别被预测成哪一类的次数。
misclassified_dir 保存预测错误的图片，便于检查原因。
save_every 每隔指定轮数额外保留一份断点。
grad_clip grad_clip_norm 限制梯度总范数，避免单次更新过大。
max_misclassified 限制每次最多导出多少张错例。
t0 time perf_counter elapsed 记录本轮从训练到验证所用的时间。
tr_stats 收集这一轮的训练损失和准确率。
val_stats 汇总验证损失、准确率和宏平均 F1。
current_score 取出本轮用于比较模型的验证分数。
row 整理这一轮的学习率和训练、验证指标。
is_best 判断这轮得分是否超过历史最佳。
best_eval 刷新最佳分数后重新验证并导出错例。
save_checkpoint 保存模型和优化器状态，供恢复训练使用。
log_metrics log_image 把本轮指标或混淆矩阵写入实验记录。
_sync_artifacts_to_dir 复制已保存的训练结果到备份目录。
exc 记录同步过程中出现的问题。
mark 在输出中标出刷新最佳成绩的轮次。
finish 结束本次记录，确保日志写完。
MuseDashWindowDataset Dataset 先保存路径和标签，需要时才读取切片。
root_dir 按类别组织训练或验证切片的根目录。
transform Callable 取出图片后调用的变换函数。
Image open raw 从磁盘打开原图，读完后释放文件。
return_path 验证时额外返回图片路径，方便找回错例。
class_to_id name idx 按固定类别顺序把名称映射成整数编号。
samples 保存图片路径与标签的配对，按下标访问。
class_counts 统计每一类有多少张图，供计算损失权重。
_scan_samples 扫描各类别目录，建立样本索引并统计数量。
cls_name cls_dir 当前正在扫描的类别及其图片目录。
is_dir is_file iterdir 遍历目录时区分图片文件和子目录。
label 当前图片对应的整数类别编号。
file_path img_path 记录当前样本的磁盘位置。
IMAGE_EXTENSIONS 只收录支持的图片格式。
__len__ 返回样本总数，让加载器安排批次。
__getitem__ index 按下标取图和标签，验证时还可以带上路径。
img convert 将原图统一转成三通道彩色图再做变换。
compute_class_weights power 用反频率的幂平滑类别权重，默认开平方。
counts tensor 把各类样本数转成浮点张量，便于计算权重。
ones_like zeros_like 创建形状相同、全为一或全为零的张量。
weights 为每个类别保存一个损失权重。
positive any 找出有样本的类别，避免除以零。
pow 按指定指数缩小类别间的权重差距。
mean_w mean 计算非空类别的平均权重，用来统一权重尺度。
build_train_transform ops 依次缩放、随机增强、转成张量并归一化。
enable 控制是否启用随机增强。
Resize 把切片缩放到网络要求的尺寸。
cj 保存颜色扰动的范围。
aff RandomAffine 随机平移或缩放图像，模拟判定窗的位置偏差。
IMAGENET_MEAN IMAGENET_STD 三个通道各有一组均值和标准差。
erasing_p RandomErasing 按概率遮住小块图像，让模型利用其他区域。
build_eval_transform 只缩放和归一化，让验证和推理使用相同输入格式。
SimpleMuseDashCNN 用四级卷积把判定窗分成四类。
base_channels c1 c2 c3 c4 每过一级卷积，输出通道数就翻倍。
features feat 提取四级特征，默认输出 256 张 4×4 特征图。
pooled 每个通道平均成一个数，保留两个长度为 1 的空间轴。
build_model arch 按配置选择网络，默认使用四级轻量卷积网络。
pretrained 决定是否载入已有的预训练权重。
models resnet18 mobilenet_v3_small 可选的图像骨干网络，使用时需替换分类头。
in_features fc 最后一层接收的特征数决定分类头的输入宽度。
batch 一批图像和标签，验证时还可能带有路径。
autocast 根据运算选择合适的精度，处理器演示中关闭。
scale 放大损失后再反传，减小低精度下的数值损失。
unscale_ 裁剪之前先把梯度还原到实际尺度。
clip_grad_norm_ 梯度总范数超过上限时，按同一比例缩小。
update 根据有无溢出调整下一次的缩放倍数。
y_true t_list t_id 保存验证图片的真实类号。
y_pred p_list p_id 保存模型预测的类号，顺序与真实标签一致。
misclassified exported export_misclassified_samples 记录预测错误的样本，供训练后复查。
paths p_str 验证图片的路径，用来追溯预测错例。
probs softmax 把每行得分换成总和为 1 的类别概率。
confs max c_list conf 取出每张图的最高概率作为预测置信度。
detach cpu 把结果从求导过程分离并移回处理器。
extend 把本批结果逐项追加到整轮列表。
metrics compute_classification_metrics 汇总各类别表现，每类等权计算宏平均 F1。
"""
NOTES = {}
for line in _NOTES.strip().splitlines():
    names, note = re.split(r" (?=[一-龥])", line, maxsplit=1)
    NOTES.update(dict.fromkeys(names.split(), note))

_GROUPS = [
    ("prep", "准备数据", "prep", "raw", ["raw", "dataset", "transform", "batch"]),
    ("model", "建模型", "prep", "arch", ["arch"]),
    ("train", "训练一批", "loop", "loss", ["forward", "logits", "loss", "backward", "step"]),
    ("eval", "验证", "eval", "evaluate", ["evaluate"]),
    ("record", "记录结果", "eval", "history", ["history"]),
]
_TASK_GROUPS = {
    "lab02": [[0,1],[2],[3,4],[5],[]],
    "lab03": [[0],[1,2,3,4],[],[],[]],
    "v1": [[0,1],[2],[3,4],[5],[]],
}
_LESSONS = {
    "raw": ("原图", "图片从哪里来？", "先分清训练集和验证集，再从训练集中取出一张原图。", "分别打开训练集和验证集。", "两份数据来自不同划分", "样本和标签一一对应"),
    "dataset": ("取样", "下标怎样变成一对样本？", "用同一个下标取图像和类号，随后由加载器把它们拼成一批。", "准备训练和验证用的数据集。", "检查样本总数", "取一项核对图片和类号"),
    "transform": ("变换", "像素怎样变成网络输入？", "像素转成浮点数后，每个通道先减均值，再除以标准差。", "按输入通道数设置变换。", "先转张量再归一化", "验证时不加随机扰动"),
    "batch": ("拼批", "一轮有多少批？", "6000 张图分成 93 个整批，最后 48 张也算一批。", "把样本分成最多 64 张一批。", "训练打乱，验证保持顺序", "末批按实际张数统计"),
    "arch": ("网络结构", "模型怎样把图片变成得分？", "把 28×28 个像素展成 784 个数，经 256 个隐藏单元得到十类得分。", "写出模型的各层和前向顺序。", "检查相邻两层的特征数", "输出列数等于类别数"),
    "forward": ("前向", "一批图像如何送进模型？", "先切到训练模式，再调用模型。每张图都沿同一条路径经过各层。", "用本批图像调用模型。", "模型和图像在同一设备", "保留批次轴"),
    "logits": ("得分", "哪一列是模型的选择？", "每行最高分所在的列就是预测类号，原始得分可以是负数。", "从每行得分取出预测类别。", "沿类别轴找最大值的位置", "每张图只得到一个类号"),
    "loss": ("损失", "这一批错了多少？", "交叉熵对照每张图的原始得分和正确类号，算出整批的平均损失。", "用 criterion 计算当前批次的平均损失。", "直接传入原始得分，不先求概率", "标签是一维 int64 张量", "损失是有限的标量"),
    "backward": ("反传", "怎样知道各参数该往哪调？", "清掉旧梯度，再从损失反向求导。每个参数都会收到本批的梯度。", "清空旧梯度并对本批损失反传。", "清零在反传之前", "反传前保留计算图"),
    "step": ("更新", "梯度怎么算进新参数？", "AdamW 结合梯度和历史动量调整步长，更新后的参数供下一批使用。", "让优化器更新一次参数。", "先反传再更新", "跨批复用同一个优化器"),
    "evaluate": ("独立验证", "换一批没学过的图片会怎样？", "切换到验证模式，关闭求导，只统计验证集上的表现，保持参数不变。", "遍历验证集并计算准确率。", "关闭随机丢弃和求导", "不更新参数", "用猜对的张数除以总张数"),
    "history": ("记录", "怎样比较每一轮的效果？", "每轮结束记下训练损失、验证损失和验证准确率，再比较它们的变化。", "在每轮验证后记录指标。", "记录放在批循环之外", "分清训练和验证指标"),
}
_KEYS = {
    "lab02": [
        "main.train_full main.val_full", "main.train_ds main.val_ds main.Subset", "main.tf main.ToTensor main.Normalize",
        "main.train_loader main.val_loader main.DataLoader", "main.SimpleMLP SimpleMLP.net SimpleMLP.forward",
        "train.logits train.model train.images", "train.argmax train.logits train.labels",
        "train.loss train.logits train.labels main.criterion", "train.backward train.zero_grad train.loss",
        "train.step main.optimizer main.AdamW", "main.evaluate eval.loss eval.logits eval.labels",
        "main.history main.epoch main.val_acc"],
    "lab03": [
        "main.train_full main.val_full", "main.train_ds main.val_ds main.Subset", "main.train_tf main.eval_tf main.ColorJitter",
        "main.train_loader main.val_loader main.DataLoader", "main.MiniCIFARCNN MiniCIFARCNN.stage1 MiniCIFARCNN.pool MiniCIFARCNN.head",
        "main.logits main.cnn main.imgs", "main.argmax main.logits main.labels",
        "main.loss main.logits main.labels main.criterion", "main.backward main.zero_grad main.loss",
        "main.step main.optimizer main.AdamW", "main.eval main.inference_mode main.preds",
        "main.val_acc main.epoch main.tr_loss"],
    "v1": [
        "main.train_ds main.val_ds main.mods", "dataset.MuseDashWindowDataset MuseDashWindowDataset.__getitem__ MuseDashWindowDataset.return_path",
        "transforms.build_train_transform transforms.build_eval_transform build_train_transform.ops",
        "main.train_loader main.val_loader main.pin_memory", "model.SimpleMuseDashCNN model.build_model SimpleMuseDashCNN.features",
        "train.logits train.model train.images", "train.preds train.logits train.targets",
        "train.loss main.class_weights dataset.compute_class_weights main.criterion",
        "train.backward train.zero_grad train.clip_grad_norm_", "train.step train.scaler main.optimizer",
        "trainer.evaluate_one_epoch eval.metrics eval.paths", "main.is_best main.history main.best_ckpt_path main.last_ckpt_path"],
}
_OVERRIDES = {
    "lab03": dict(transform="训练图随机改变亮度和对比度，验证图只转成张量并按三个通道归一化。",
                  batch="8000 张训练图正好分成 125 批，每批 64 张。",
                  arch="三级卷积让宽高从 32 缩到 4，最后把 128 个通道各压成一个数。",
                  evaluate="验证时直接取每行最高分的类号，只统计准确率，不计算验证损失。",
                  history="每轮打印训练损失和验证准确率，连续观察六轮的变化。"),
    "v1": dict(raw="从训练和验证目录读取判定窗切片，目录名决定类别。",
               dataset="先登记路径，用到时才读图。验证集还会返回路径，方便找回错例。",
               transform="训练时可随机调色、平移和擦除局部。验证和实机推理共用确定的变换。",
               batch="训练图片数除以 64，余下的图片单独成批。验证时还要保留路径。",
               arch="四次池化把 64×64 压到 4×4，再把 256 个通道的均值映射为四类得分。",
               loss="按类别频率的平方根取倒数，给少见类别更大权重，再算加权平均损失。",
               backward="显卡上可先放大损失再求导。裁剪前要还原梯度，处理器上直接反传。",
               evaluate="汇总真实和预测类号，每类独立计算 F1 再取平均，少见类也占同样分量。",
               history="每轮保存最近断点，宏平均 F1 刷新纪录时另存最佳模型。"),
}

_TYPES = {
    "DataLoader": "loader train_loader val_loader", "AdamW": "optimizer", "CrossEntropyLoss": "criterion",
    "nn.Module": "cnn model net head pool stage1 stage2 stage3 features classifier block",
    "Dataset": "train_full val_full train_ds val_ds", "torch.device": "device",
    "Compose": "tf train_tf eval_tf", "int": "epoch bs batch_size total correct tr_total tr_correct val_correct val_total num_classes image_size",
    "float": "lr wd tr_loss tr_acc val_loss val_acc total_loss dropout power", "dict": "cfg mods tr_stats val_stats row history",
    "bool": "smoke enable is_best resume use_amp amp_enabled return_path", "Path": "root root_dir output_dir file_path img_path",
}
_EFFECTS = {"step": "原地更新有梯度的参数，通常没有返回值。", "zero_grad": "清除上批梯度，不改参数。",
            "backward": "梯度累加到各参数的 grad 中。", "train": "启用训练模式。", "eval": "切换到验证模式。",
            "append": "修改原列表，不返回新列表。", "clip_grad_norm_": "原地缩放梯度，返回裁剪前的总范数。"}


def _view(key, doc):
    scope, name = key.split(".")[0], key.split(".")[-1]
    if scope == "eval" or name in ("evaluate", "evaluate_one_epoch", "eval", "inference_mode", "val_correct", "val_total"):
        return "evaluate"
    if name in ("loss", "criterion", "CrossEntropyLoss", "class_weights", "compute_class_weights") or scope == "compute_class_weights":
        return "loss"
    if name in ("zero_grad", "backward", "scale", "clip_grad_norm_", "unscale_", "grad_clip_norm", "grad_clip"):
        return "backward"
    if name in ("optimizer", "AdamW", "step", "lr", "wd", "scaler", "update", "Adam", "SGD"):
        return "step"
    if name in ("logits", "argmax", "preds"):
        return "logits"
    if scope == "train" or name in ("imgs", "labels", "train", "train_one_epoch"):
        return "forward"
    if doc == "model" or scope in ("SimpleMLP", "MiniCIFARCNN", "_conv_block") or name in ("model", "cnn", "SimpleMLP", "MiniCIFARCNN", "_conv_block"):
        return "arch"
    if doc == "transforms" or name in ("tf", "train_tf", "eval_tf", "ToTensor", "Normalize", "ColorJitter", "Compose"):
        return "transform"
    if doc == "dataset" or name in ("train_ds", "val_ds", "Subset"):
        return "dataset"
    if name in ("DataLoader", "train_loader", "val_loader", "num_workers", "pin_memory"):
        return "batch"
    if name in ("train_full", "val_full", "datasets", "FashionMNIST", "CIFAR10", "root", "run_training", "mods", "main", "device"):
        return "raw"
    return "history"


def _card(stage, doc, key, name, kind, scope):
    k, c, side = {"lab02": (10,1,28), "lab03": (10,3,32), "v1": (4,3,64)}[stage]
    what = NOTES[name]
    typ = next((t for t, names in _TYPES.items() if name in names.split()), {
        "function": "函数", "class": "类", "module": "模块", "param": "参数", "value": "变量"}[kind])
    api = next((a for a in APIS if a.split(".")[-1] == name), None)
    effects = [_EFFECTS[name]] if name in _EFFECTS else []
    dims = dtype = device = constraint = None
    args, pitfalls = [], []
    if name in ("images", "imgs", "labels", "targets", "logits", "loss", "preds", "probs", "confs", "feat", "pooled", "class_weights", "counts", "positive") or key.endswith(".forward.x") or key == "compute_class_weights.weights":
        shape = {"images": ("BCHW", ["B", c, side, side]), "logits": ("BK", ["B", k]), "loss": ("", []),
                 "feat": ("BCHW", ["B",256,4,4]), "pooled": ("BCHW", ["B",256,1,1]), "weights": ("K", [k])}
        group = "images" if name in ("x","imgs") else "logits" if name == "probs" else "weights" if name in ("class_weights","counts","positive") else name
        dims = port(name, *shape.get(group, ("B", ["B"])))["dims"]
        typ, device = "Tensor", "cpu" if scope == "compute_class_weights" else "device"
        dtype = "int64" if name in ("labels","targets","preds") else "bool" if name == "positive" else "float32"
        if name in ("labels","targets","preds"):
            constraint = f"每个编号都在 0 到 {k-1} 之间。"
        if name == "logits":
            constraint = "原始得分可正可负，每行不必加起来等于 1。"
        if name == "loss":
            api = "torch.nn.CrossEntropyLoss"
            constraint = f"非负标量，均匀猜测时约为 {2.303 if k==10 else 1.386}。"
            if scope == "eval":
                what = "验证批的平均交叉熵，只用于统计，不参与反传。"
            else:
                pitfalls.append(dict(wrong="先用 item() 取数", why="普通数字没有计算图，无法反传。"))
            for param, value in [("input", "logits"), ("target", "targets" if stage == "v1" else "labels")]:
                args.append(dict(param=param, value_expr=value, symbol=scope+"."+value))
    if name == "optimizer" and scope == "main":
        model = "cnn" if stage == "lab03" else "model"
        args = [dict(param="params", value_expr=model+".parameters()", symbol="main."+model),
                dict(param="lr", value_expr="lr" if stage=="v1" else "1e-3", symbol="main.lr" if stage=="v1" else None)]
        if stage != "lab02":
            args.append(dict(param="weight_decay", value_expr="wd" if stage=="v1" else "1e-4",
                             symbol="main.wd" if stage=="v1" else None))
    if key == "main.criterion" and stage == "v1":
        args = [dict(param="weight", value_expr="class_weights", symbol="main.class_weights")]
    if name in ("criterion", "optimizer"):
        api = "torch.nn.CrossEntropyLoss" if name == "criterion" else "torch.optim.AdamW"
    if name in ("train_loader", "val_loader"):
        api = "torch.utils.data.DataLoader"
        ds = name.removesuffix("_loader") + "_ds"
        args = [dict(param="dataset", value_expr=ds, symbol="main."+ds),
                dict(param="batch_size", value_expr='int(data_cfg["batch_size"])' if stage=="v1" else "64", symbol=None),
                dict(param="shuffle", value_expr=str(name=="train_loader"), symbol=None)]
    if key == "main.scheduler.step":
        what, effects, api = "一轮结束后调整下一轮的学习率。", ["改变优化器中的学习率。"], None
    if key == "train.scaler.step":
        what, api = "检查梯度是否溢出，数值正常才让优化器更新。", None
    if key == "main.x":
        what = "打印时逐个取出的类别权重。"
    if key == "build_model.weights":
        what = "为可选骨干网络选择预训练参数，留空时随机初始化。"
    if key == "compute_class_weights.total":
        what, typ = "把所有类别的样本数相加。", "float"
    if stage == "lab03" and name == "tr_loss":
        what = "累加本轮每批的损失总和，打印时再除以图片数。"
    if stage == "v1" and name == "history":
        typ = "list"
    sub = "history" if key == "main.scheduler.step" else _view(key, doc)
    step = next(group[0] for group in _GROUPS if sub in group[-1])
    return dict(id=key, name=name, kind=kind, scope={"train":"train_one_epoch", "eval":"evaluate_one_epoch" if stage=="v1" else "evaluate"}.get(scope, scope),
                doc=doc, defined_anchor=key, what=what, type_label=typ, dims=dims, dtype=dtype, device=device,
                constraint=constraint, from_links=[], to_links=[], api_ref=api, call_args=args, effects=effects,
                pitfalls=pitfalls, view_step=step, view_substep=sub)


def _symbols(stage):
    cards = {}
    root = Path(__file__).resolve().parents[2]
    def connect(src, dest, reason=None):
        if src == dest:
            return
        incoming, outgoing = cards[dest]["from_links"], cards[src]["to_links"]
        link = dict(anchor=src, symbol=src, label=cards[src]["name"])
        if link not in incoming:
            incoming.append(link)
        if not any(link["symbol"] == dest for link in outgoing):
            outgoing.append(dict(anchor=dest, symbol=dest, why=reason or "传给 " + cards[dest]["name"][:15]))

    for doc, file in FILES[stage].items():
        path = (root / file).resolve()
        if not path.is_relative_to(root) or path != root / file:
            raise ValueError("课程文件路径无效。")
        idx = index(stage, doc, path.read_text("utf-8-sig"))
        for key, (name, kind, scope) in idx.names.items():
            cards[key] = _card(stage, doc, key, name, kind, scope)
        for stmt, uses in idx.statements.items():
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.Expr, ast.Return)):
                continue
            inputs = list(dict.fromkeys(k for k,r in uses if r == "read" and cards[k]["name"] not in ("self", "nn", "torch")))
            outputs = [k for k,r in uses if r == "write"]
            if isinstance(stmt, ast.Expr):
                if not isinstance(stmt.value, ast.Call) or stmt.value.func not in idx.keys:
                    continue
                outputs = [idx.keys[stmt.value.func]]
            elif isinstance(stmt, ast.Return):
                outputs = [idx.enclosing[stmt]]
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Tuple) and len(outputs) == len(stmt.value.elts):
                # 平行解包逐项配对，不能把 labels.to(device) 连到 images。
                for out, expr in zip(outputs, stmt.value.elts):
                    for node in ast.walk(expr):
                        if node in idx.keys and idx.keys[node] in inputs:
                            connect(idx.keys[node], out)
                continue
            for out in outputs:
                for src in inputs:
                    connect(src, out)
    if stage != "lab03":
        for scope, loader in (("train", "train_loader"), ("eval", "val_loader")):
            for name in ("model", "device", "loader", "criterion", "optimizer"):
                if scope == "eval" and name == "optimizer":
                    continue
                connect("main." + (loader if name == "loader" else name), scope+"."+name,
                        "传给训练函数" if scope == "train" else "传给验证函数")
    if stage == "v1":
        for source, target in [("transforms.build_train_transform", "main.train_tf"),
                               ("transforms.build_eval_transform", "main.eval_tf"),
                               ("dataset.MuseDashWindowDataset", "main.train_ds"),
                               ("dataset.MuseDashWindowDataset", "main.val_ds"),
                               ("model.build_model", "main.model"),
                               ("dataset.compute_class_weights", "main.class_weights"),
                               ("trainer.train_one_epoch", "main.tr_stats"),
                               ("trainer.evaluate_one_epoch", "main.val_stats")]:
            connect(source, target, "返回 " + target.split(".")[-1])
    prefix = "main" if stage == "lab03" else "train"
    connect(prefix+".backward", prefix+".step", "用新梯度更新参数")
    for key, card in cards.items():
        if card["name"] == "loss" and card["view_step"] == "train":
            prefix = key.split(".")[0]
            dest = prefix + (".tr_loss" if stage == "lab03" else ".total_loss")
            card["to_links"] = [dict(anchor=prefix+".backward", symbol=key, why="沿计算图求参数梯度"),
                                dict(anchor=dest+"+=", symbol=dest, why="按本批张数累计损失")]
    return cards


def stage(key, task_group, title, subtitle, classes, english, epochs, batches, last):
    cards = _symbols(key)
    steps = []
    key_sets = iter(_KEYS[key])
    for (sid, label, zone, default, subs), tasks in zip(_GROUPS, _TASK_GROUPS[key], strict=True):
        children = []
        for sub in subs:
            short, question, summary, prompt, *checks = _LESSONS[sub]
            summary = _OVERRIDES.get(key, {}).get(sub, summary)
            keys = next(key_sets).split()
            anchor = keys[0]
            slot = "forward" if sub == "arch" else None if sub == "history" else sub
            view = VIEWS[ORDER.index(slot)] if slot else None
            if slot == "forward" and key != "lab02":
                view = "fmap_strip"
            children.append(dict(id=sub, short=short, doc=cards[anchor]["doc"], anchor=anchor,
                                 question=question, summary=summary, view_kind=view, trace_key=slot,
                                 key_symbols=keys, exercise=dict(mask_anchors=[anchor], prompt=prompt, checks=checks)))
        steps.append(dict(id=sid, short=label, zone=zone, default_substep=default,
                          progress_ids=[TASKS[task_group][i] for i in tasks], substeps=children))
    return dict(id=key, title=title, short_label=title.split(" ·")[0], subtitle=subtitle,
                compare_base="lab02" if key=="lab03" else None, classes=classes, classes_en=english.split(),
                default_seed=42, batch_size=64, epochs=epochs, expected_batches=batches, last_batch_size=last,
                documents=[dict(id=d, title=Path(f).name, default=d=="main") for d,f in FILES[key].items()],
                steps=steps, symbols=cards)


STAGES = [
    stage("lab02", LAB2, "Lab 02 · MLP", "Fashion-MNIST 28×28 灰度 10 分类",
          ["T 恤","裤子","套头衫","连衣裙","外套","凉鞋","衬衫","运动鞋","包","短靴"],
          "T-shirt Trouser Pullover Dress Coat Sandal Shirt Sneaker Bag Boot", 5, 94, 48),
    stage("lab03", LAB3, "Lab 03 · CNN", "CIFAR-10 32×32 彩色 10 分类",
          "飞机 汽车 鸟 猫 鹿 狗 青蛙 马 船 卡车".split(),
          "Airplane Automobile Bird Cat Deer Dog Frog Horse Ship Truck", 6, 125, 64),
    stage("v1", TRAIN, "V1 · 实机训练", "判定窗 64×64 彩色 4 分类",
          "empty hit gear hold".split(), "empty hit gear hold", 30, None, None),
]
COURSE = dict(schema_version=4, dim_roles=ROLES, apis=APIS, stages=STAGES, capsules=CAPSULES)

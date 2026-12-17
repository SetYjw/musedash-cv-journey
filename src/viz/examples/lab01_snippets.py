"""三个问题各自需要的最小代码。"""

layout = """import torch

# hit 和 hold 是两张 96×96 的彩色图，形状都是 (H, W, C)，
# 每个像素存 R、G、B 三个 0–255 的整数。
raw_batch = torch.stack([hit, hold])  # 叠成一批 (2, 96, 96, 3)


def preprocess_batch(raw):
    # 只调换轴的顺序：(B, H, W, C) → (B, C, H, W)，
    # 再转成小数并除以 255，缩放到 0–1。
    return raw.permute(0, 3, 1, 2).float() / 255


images = preprocess_batch(raw_batch)
print(images.shape)  # torch.Size([2, 3, 96, 96])
"""

fit = """import torch

# 128 个点正好落在 y = 3.5x − 1.2 上（去掉了笔记本里的噪声，
# 方便逐步核对数字）。x 和 y 的形状都是 (128, 1)。
x = torch.linspace(-2, 2, 128).reshape(-1, 1)
y = 3.5 * x - 1.2

# 要学的两个参数，都从 0 开始。requires_grad=True 让 PyTorch
# 记住它们参与过哪些运算，之后才能求导。
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.05  # 学习率：每次沿负梯度走多远

for step in range(200):
    # 1. 前向：用当前的直线给每个 x 算一个预测值
    pred = w * x + b
    # 2. 算误差：预测与目标之差的平方，再取平均
    loss = ((pred - y) ** 2).mean()
    # 3. 求导：算出损失对 w、b 的斜率，存进 w.grad、b.grad
    loss.backward()
    # 4. 更新：沿斜率的反方向走一小步。no_grad 表示
    #    这一步只改数值，不记进计算图
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    # 梯度会累加，进入下一步之前先清零
    w.grad.zero_()
    b.grad.zero_()
"""

accumulate = """import torch

# 只有一个元素的张量，值是 1.0，并要求记录梯度
demo = torch.tensor([1.0], requires_grad=True)

# 3 * demo 对 demo 的导数是 3
(3 * demo).backward()
print(demo.grad)  # tensor([3.])：第一次得到 3

# 不清零再反传一次：新算出的 3 加到原来的 3 上
(3 * demo).backward()
print(demo.grad)  # tensor([6.])：又加了 3

# 先清零再反传：只剩这一次的 3
demo.grad.zero_()
(3 * demo).backward()
print(demo.grad)  # tensor([3.])
"""

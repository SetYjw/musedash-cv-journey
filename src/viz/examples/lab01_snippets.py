"""三个问题各自需要的最小代码。"""

layout = """import torch

# hit 和 hold 是两张 96 × 96 的 RGB 图，每个通道取值 0 到 255。
raw_batch = torch.stack([hit, hold])


def preprocess_batch(raw):
    return raw.permute(0, 3, 1, 2).float() / 255


images = preprocess_batch(raw_batch)
print(images.shape)
"""

fit = """import torch

# 这次去掉了笔记本里的随机噪声，方便逐步核算。
x = torch.linspace(-2, 2, 128).reshape(-1, 1)
y = 3.5 * x - 1.2
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.05

for step in range(200):
    pred = w * x + b
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_()
    b.grad.zero_()
"""

accumulate = """import torch

demo = torch.tensor([1.0], requires_grad=True)
(3 * demo).backward()
print(demo.grad)  # 第一次得到 3

(3 * demo).backward()
print(demo.grad)  # 又加了 3

demo.grad.zero_()
(3 * demo).backward()
print(demo.grad)  # 清零后只算这一次
"""

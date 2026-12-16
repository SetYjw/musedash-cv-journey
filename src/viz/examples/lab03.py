import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def _conv_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1,
                  bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class MiniCIFARCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stage1 = _conv_block(3, 32)
        self.stage2 = _conv_block(32, 64)
        self.stage3 = _conv_block(64, 128)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        return self.head(x)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args(argv).smoke
    root = (Path(__file__).resolve().parents[3]
            / "labs" / "_lab_data")
    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    train_tf = transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    try:
        train_full = datasets.CIFAR10(
            root, train=True, download=False,
            transform=train_tf)
        val_full = datasets.CIFAR10(
            root, train=False, download=False,
            transform=eval_tf)
    except RuntimeError:
        raise SystemExit(
            f"没找到 CIFAR10：{root}") from None

    train_ds = Subset(train_full, range(112 if smoke else 8000))
    val_ds = Subset(val_full, range(32 if smoke else 1000))
    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False)

    cnn = MiniCIFARCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        cnn.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, 2 if smoke else 7):
        cnn.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = cnn(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            bs = labels.size(0)
            tr_loss += float(loss.item()) * bs
            tr_correct += int(
                (logits.argmax(dim=1) == labels).sum().item())
            tr_total += bs

        cnn.eval()
        val_correct, val_total = 0, 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = cnn(imgs).argmax(dim=1)
                val_correct += int(
                    (preds == labels).sum().item())
                val_total += labels.size(0)
        val_acc = val_correct / val_total
        print(f"第 {epoch} 轮  "
              f"训练损失 {tr_loss / tr_total:.4f}  "
              f"验证准确率 {val_acc:.2%}")


if __name__ == "__main__":
    main()

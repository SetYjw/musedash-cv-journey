import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class SimpleMLP(nn.Module):
    def __init__(self, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 10),
        )

    def forward(self, x):
        return self.net(x)


def train_one_epoch(model, loader, criterion, optimizer,
                    device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        correct += int(
            (logits.argmax(dim=1) == labels).sum().item())
        total += bs
    return total_loss / total, correct / total


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        correct += int(
            (logits.argmax(dim=1) == labels).sum().item())
        total += bs
    return total_loss / total, correct / total


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args(argv).smoke
    root = (Path(__file__).resolve().parents[3]
            / "labs" / "_lab_data")
    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    try:
        train_full = datasets.FashionMNIST(
            root, train=True, download=False, transform=tf)
        val_full = datasets.FashionMNIST(
            root, train=False, download=False, transform=tf)
    except RuntimeError:
        raise SystemExit(
            f"没找到 FashionMNIST：{root}") from None

    train_ds = Subset(train_full, range(112 if smoke else 6000))
    val_ds = Subset(val_full, range(32 if smoke else 1000))
    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False)

    model = SimpleMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    history = {"tr_loss": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, 2 if smoke else 6):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device)
        history["tr_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"第 {epoch} 轮  训练损失 {tr_loss:.4f}  "
              f"验证准确率 {val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()

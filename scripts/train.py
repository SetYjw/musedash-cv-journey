"""V1 统一 CLI 训练入口（同时用于本地快速调试与 Google Colab GPU 云端训练）。

用法示例：
    # 1. 使用你自己填完的 src/ 脚手架训练（学习主线）
    python scripts/train.py --config configs/v1_train.yaml

    # 2. 在填完 TODO 前，先加 --use-solution 用参考版跑通全流程或对照基线
    python scripts/train.py --config configs/v1_train.yaml --use-solution

    # 3. Colab 断连后无缝断点续训
    python scripts/train.py --config configs/v1_train.yaml --resume
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.engine.evaluator import plot_confusion_matrix
from src.interfaces import CLASS_NAMES
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_train_config
from src.utils.logger import ExperimentLogger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_training_modules(use_solution: bool) -> dict[str, Any]:
    if use_solution:
        from solutions.data.dataset import MuseDashWindowDataset, compute_class_weights
        from solutions.data.transforms import build_eval_transform, build_train_transform
        from solutions.engine.trainer import evaluate_one_epoch, train_one_epoch
        from solutions.models.simple_cnn import build_model
    else:
        from src.data.dataset import MuseDashWindowDataset, compute_class_weights
        from src.data.transforms import build_eval_transform, build_train_transform
        from src.engine.trainer import evaluate_one_epoch, train_one_epoch
        from src.models.simple_cnn import build_model

    return {
        "MuseDashWindowDataset": MuseDashWindowDataset,
        "compute_class_weights": compute_class_weights,
        "build_train_transform": build_train_transform,
        "build_eval_transform": build_eval_transform,
        "build_model": build_model,
        "train_one_epoch": train_one_epoch,
        "evaluate_one_epoch": evaluate_one_epoch,
    }


def _sync_artifacts_to_dir(output_dir: Path, sync_dir: Path, sync_best: bool) -> None:
    """将核心断点与指标原子同步到持久目录（如 Colab Google Drive），防止训练中途断连丢进度。"""
    sync_dir.mkdir(parents=True, exist_ok=True)
    files = ["last.pth", "metrics.jsonl"]
    if sync_best:
        files.extend(["best.pth", "confusion_matrix_best.png"])
    for fname in files:
        src = output_dir / fname
        if src.exists():
            dst = sync_dir / fname
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dst)


def run_training(
    cfg: dict[str, Any],
    use_solution: bool = False,
    resume: bool = False,
    device_override: str = "",
    sync_dir: str | Path | None = None,
) -> dict[str, Any]:
    """核心训练流程函数（同时供 CLI 与测试套件调用）。"""
    set_seed(int(cfg.get("seed", 42)))
    mods = _load_training_modules(use_solution=use_solution)

    if device_override:
        device = torch.device(device_override)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Train] 运行设备: {device} ({gpu_name}) | 代码实现: {'solutions (参考版)' if use_solution else 'src (学习者实现)'}")

    data_cfg = cfg["data"]
    aug_cfg = cfg["augmentations"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    ckpt_cfg = cfg["checkpoint"]
    log_cfg = cfg["logging"]

    image_size = int(data_cfg["image_size"])
    class_names = tuple(data_cfg.get("class_names", CLASS_NAMES))
    output_dir = Path(ckpt_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_tf = mods["build_train_transform"](image_size=image_size, aug_cfg=aug_cfg)
    eval_tf = mods["build_eval_transform"](image_size=image_size)

    train_ds = mods["MuseDashWindowDataset"](
        root_dir=data_cfg["train_dir"],
        transform=train_tf,
        class_names=class_names,
        return_path=False,
    )
    val_ds = mods["MuseDashWindowDataset"](
        root_dir=data_cfg["val_dir"],
        transform=eval_tf,
        class_names=class_names,
        return_path=True,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(
            f"训练集或验证集为空！train={len(train_ds)} ({data_cfg['train_dir']}), "
            f"val={len(val_ds)} ({data_cfg['val_dir']})"
        )

    print(f"[Train] 训练集: {len(train_ds)} 张，各类计数: {dict(zip(class_names, train_ds.class_counts))}")
    print(f"[Train] 验证集: {len(val_ds)} 张，各类计数: {dict(zip(class_names, val_ds.class_counts))}")

    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=int(data_cfg["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(data_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = mods["build_model"](model_cfg, num_classes=len(class_names)).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Train] 模型架构: {model_cfg['arch']} | 参数量: {param_count:,}")

    class_weights = None
    if bool(data_cfg.get("use_class_weights", True)):
        class_weights = mods["compute_class_weights"](
            train_ds.class_counts,
            power=float(data_cfg.get("class_weight_power", 0.5)),
        ).to(device)
        print(f"[Train] 启用类别不平衡权重: {[round(x, 3) for x in class_weights.tolist()]}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg["lr"])
    wd = float(train_cfg.get("weight_decay", 1e-4))
    if opt_name == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    epochs = int(train_cfg["epochs"])
    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        if sched_name == "cosine"
        else None
    )

    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    start_epoch = 1
    best_metric = -1.0
    monitor_key = str(ckpt_cfg.get("monitor_metric", "val_macro_f1"))

    if resume:
        resume_target = Path(ckpt_cfg.get("resume_path") or (output_dir / "last.pth"))
        if resume_target.exists():
            meta = load_checkpoint(
                resume_target,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                map_location=device,
            )
            start_epoch = meta["epoch"] + 1
            best_metric = meta["best_metric"]
            print(
                f"[Train] 已从 {resume_target} 恢复断点：将从 Epoch {start_epoch} 继续"
                f"（历史最佳 {monitor_key}={best_metric:.4f}）"
            )
        else:
            print(f"[Train] 指定了 --resume，但未找到 {resume_target}，将从 Epoch 1 开始全新训练。")

    logger = ExperimentLogger(
        backend=str(log_cfg.get("backend", "none")),
        project=str(log_cfg.get("project", "musedash-cv-journey")),
        entity=str(log_cfg.get("entity", "")),
        run_name=str(log_cfg.get("run_name") or cfg.get("experiment_name", "musedash-v1")),
        config=cfg,
        output_dir=output_dir,
    )

    best_ckpt_path = output_dir / "best.pth"
    last_ckpt_path = output_dir / "last.pth"
    cm_path = output_dir / "confusion_matrix_best.png"
    misclassified_dir = output_dir / "misclassified_best"
    save_every = int(train_cfg.get("save_every_epochs", 5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    max_misclassified = int(train_cfg.get("max_misclassified_to_save", 24))

    history: list[dict[str, float]] = []
    try:
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.perf_counter()
            tr_stats = mods["train_one_epoch"](
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                use_amp=use_amp,
                grad_clip_norm=grad_clip,
            )
            val_stats = mods["evaluate_one_epoch"](
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                class_names=class_names,
                misclassified_dir=None,
                max_misclassified=max_misclassified,
            )
            if scheduler is not None:
                scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]
            current_score = float(val_stats.get(monitor_key, val_stats["val_macro_f1"]))
            elapsed = time.perf_counter() - t0

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": tr_stats["train_loss"],
                "train_acc": tr_stats["train_acc"],
                "val_loss": val_stats["val_loss"],
                "val_acc": val_stats["val_acc"],
                "val_macro_f1": val_stats["val_macro_f1"],
            }
            history.append(row)

            is_best = current_score > best_metric
            if is_best:
                best_metric = current_score
                # 仅在刷新最佳模型时重新导出混淆矩阵与错例，避免每个 epoch 频繁写盘
                best_eval = mods["evaluate_one_epoch"](
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    class_names=class_names,
                    misclassified_dir=misclassified_dir,
                    max_misclassified=max_misclassified,
                )
                plot_confusion_matrix(
                    best_eval["confusion_matrix"],
                    save_path=cm_path,
                    class_names=class_names,
                    title=f"Best Confusion Matrix (Epoch {epoch}, F1={best_metric:.3f})",
                )
                save_checkpoint(
                    best_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_metric=best_metric,
                    config=cfg,
                    scheduler=scheduler,
                    scaler=scaler,
                    extra={"per_class": best_eval["per_class"]},
                )

            # 优先落盘本地 Checkpoint，再上报远程看板与同步 Drive，确保断网/异常也不丢进度
            save_checkpoint(
                last_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_metric,
                config=cfg,
                scheduler=scheduler,
                scaler=scaler,
            )
            if save_every > 0 and epoch % save_every == 0:
                save_checkpoint(
                    output_dir / f"epoch_{epoch:03d}.pth",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_metric=best_metric,
                    config=cfg,
                    scheduler=scheduler,
                    scaler=scaler,
                )

            logger.log_metrics(row, step=epoch)
            if is_best:
                logger.log_image("val/confusion_matrix", cm_path, caption=f"Epoch {epoch}", step=epoch)
            if sync_dir:
                try:
                    _sync_artifacts_to_dir(output_dir, Path(sync_dir), sync_best=is_best)
                except Exception as exc:
                    print(f"[Train] 警告：同步断点到 {sync_dir} 失败（{exc}），本地权重仍已保存。")

            mark = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:4.1f}s) | "
                f"lr={current_lr:.5f} | "
                f"tr_loss={tr_stats['train_loss']:.4f} tr_acc={tr_stats['train_acc']:.3f} | "
                f"val_loss={val_stats['val_loss']:.4f} val_acc={val_stats['val_acc']:.3f} "
                f"val_f1={val_stats['val_macro_f1']:.3f}{mark}"
            )
    finally:
        logger.finish()

    print(f"\n[Train] 训练结束！最佳 {monitor_key}={best_metric:.4f}")
    print(f"        最佳权重  : {best_ckpt_path}")
    print(f"        混淆矩阵  : {cm_path}")
    print(f"        错例目录  : {misclassified_dir}")
    return {
        "best_metric": best_metric,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "confusion_matrix_path": str(cm_path),
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Muse Dash V1 统一训练入口（本地 / Colab 共用）")
    parser.add_argument("--config", type=str, default="configs/v1_train.yaml", help="训练配置文件路径")
    parser.add_argument("--resume", action="store_true", help="从 last.pth 或配置指定的 resume_path 断点续训")
    parser.add_argument("--use-solution", action="store_true", help="使用 solutions/ 中的参考实现（默认用 src/）")
    parser.add_argument("--epochs", type=int, default=0, help="覆盖配置中的 epochs（0 表示不覆盖）")
    parser.add_argument("--batch-size", type=int, default=0, help="覆盖配置中的 batch_size（0 表示不覆盖）")
    parser.add_argument("--train-dir", type=str, default="", help="覆盖配置中的训练集目录（如 /content/data/train）")
    parser.add_argument("--val-dir", type=str, default="", help="覆盖配置中的验证集目录（如 /content/data/val）")
    parser.add_argument("--output-dir", type=str, default="", help="覆盖 Checkpoint 输出目录")
    parser.add_argument(
        "--sync-dir",
        type=str,
        default="",
        help="可选：每个 Epoch 结束后同步 last.pth/best.pth 的持久化目录（如 Colab Drive 路径）",
    )
    parser.add_argument("--log-backend", type=str, default="", help="覆盖日志后端：none | wandb | swanlab")
    parser.add_argument("--device", type=str, default="", help="手动指定设备：cpu | cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_train_config(args.config)
    if args.epochs > 0:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size > 0:
        cfg["data"]["batch_size"] = args.batch_size
    if args.train_dir:
        cfg["data"]["train_dir"] = args.train_dir
    if args.val_dir:
        cfg["data"]["val_dir"] = args.val_dir
    if args.output_dir:
        cfg["checkpoint"]["output_dir"] = args.output_dir
    if args.log_backend:
        cfg["logging"]["backend"] = args.log_backend

    try:
        run_training(
            cfg=cfg,
            use_solution=args.use_solution,
            resume=args.resume,
            device_override=args.device,
            sync_dir=args.sync_dir or None,
        )
    except NotImplementedError as exc:
        print("\n" + "!" * 72)
        print(f"[教学提示] 检测到你尚未完成某个练习槽：{exc}")
        print("你有两种选择：")
        print("  1. 按 docs/01_LEARNING_ROADMAP.md 的指引亲手填完对应 TODO 后重试（强烈推荐）；")
        print("  2. 想先验证云端/本地流水线，请加参数 `--use-solution` 运行参考实现。")
        print("!" * 72)
        sys.exit(1)


if __name__ == "__main__":
    main()

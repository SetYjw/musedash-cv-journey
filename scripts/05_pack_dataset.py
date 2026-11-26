"""V0 数据集检查、分层划分 train/val 并打成单一 dataset.zip 供上传 Google Drive。

用法示例：
    python scripts/05_pack_dataset.py --input-dir data/labeled --output-dir data/dataset --zip-path data/dataset.zip
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.interfaces import CLASS_NAMES

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def pack_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """按类别分层划分 train/val 并压缩为单一 zip（供 CLI 与冒烟测试共用）。"""
    src_root = Path(input_dir)
    dst_root = Path(output_dir)
    zip_dst = Path(zip_path)

    if not src_root.exists():
        raise FileNotFoundError(f"已标注目录不存在: {src_root.resolve()}")
    if not (0.05 <= val_ratio <= 0.5):
        raise ValueError(f"val_ratio 建议在 [0.05, 0.5] 之间，当前为 {val_ratio}")

    if dst_root.exists():
        shutil.rmtree(dst_root)
    for split in ("train", "val"):
        for cls_name in CLASS_NAMES:
            (dst_root / split / cls_name).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    summary: dict[str, dict[str, int]] = {}
    total_train = 0
    total_val = 0

    for cls_name in CLASS_NAMES:
        cls_dir = src_root / cls_name
        files = (
            sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if cls_dir.is_dir()
            else []
        )
        rng.shuffle(files)

        n_total = len(files)
        if n_total == 0:
            n_val = 0
        elif n_total == 1:
            n_val = 0
        else:
            n_val = max(1, int(round(n_total * val_ratio)))
            if n_val >= n_total:
                n_val = n_total - 1

        val_files = files[:n_val]
        train_files = files[n_val:]

        for p in train_files:
            shutil.copy2(p, dst_root / "train" / cls_name / p.name)
        for p in val_files:
            shutil.copy2(p, dst_root / "val" / cls_name / p.name)

        summary[cls_name] = {"total": n_total, "train": len(train_files), "val": len(val_files)}
        total_train += len(train_files)
        total_val += len(val_files)

    if total_train == 0:
        raise RuntimeError(f"在 {src_root} 下未找到任何有效类别图片！")

    # 打成单一 zip，内部顶层结构为 train/<cls>/... 与 val/<cls>/...
    zip_dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(dst_root.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(dst_root).as_posix()
                zf.write(file_path, arcname=arcname)

    return {
        "per_class": summary,
        "total_train": total_train,
        "total_val": total_val,
        "total": total_train + total_val,
        "zip_path": str(zip_dst),
        "zip_size_mb": zip_dst.stat().st_size / (1024 * 1024),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 4 类分布、分层划分 train/val 并打包为 dataset.zip")
    parser.add_argument("--input-dir", type=str, default="data/labeled", help="人工分拣完成目录")
    parser.add_argument("--output-dir", type=str, default="data/dataset", help="划分后的本地数据集目录")
    parser.add_argument("--zip-path", type=str, default="data/dataset.zip", help="输出 zip 压缩包路径")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例（默认 0.2）")
    parser.add_argument("--seed", type=int, default=42, help="随机划分种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = pack_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print("=" * 64)
    print("Muse Dash V1 数据集划分与打包报告")
    print("=" * 64)
    print(f"{'Class':<10} | {'Total':>6} | {'Train':>6} | {'Val':>6} | {'Share':>7}")
    print("-" * 64)
    total = stats["total"]
    for cls_name in CLASS_NAMES:
        row = stats["per_class"][cls_name]
        share = 100.0 * row["total"] / max(total, 1)
        print(f"{cls_name:<10} | {row['total']:>6} | {row['train']:>6} | {row['val']:>6} | {share:>6.1f}%")
    print("-" * 64)
    print(f"{'TOTAL':<10} | {total:>6} | {stats['total_train']:>6} | {stats['total_val']:>6} | 100.0%")
    print(f"\n压缩包已生成: {stats['zip_path']} ({stats['zip_size_mb']:.2f} MB)")

    # 给出新手友好的数据健康提示
    for cls_name in CLASS_NAMES:
        if stats["per_class"][cls_name]["total"] < 30:
            print(f"[提醒] 类别 '{cls_name}' 样本数偏少（< 30），建议补充录屏切片以提高召回率。")
    empty_share = stats["per_class"]["empty"]["total"] / max(total, 1)
    if empty_share > 0.7:
        print(
            f"[提醒] 'empty' 占比高达 {empty_share * 100:.1f}%，请保持 configs/v1_train.yaml 中 "
            "use_class_weights: true 并关注 val_macro_f1 而非仅看总准确率！"
        )


if __name__ == "__main__":
    main()

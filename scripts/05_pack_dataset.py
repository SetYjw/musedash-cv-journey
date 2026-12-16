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
    """按类别分层划分 train/val 并安全原子打包为单一 zip（先校验再生成，绝不误删源标注）。"""
    src_root = Path(input_dir).resolve()
    dst_root = Path(output_dir).resolve()
    zip_dst = Path(zip_path).resolve()

    if not src_root.exists():
        raise FileNotFoundError(f"已标注目录不存在: {src_root}")
    if src_root == dst_root or src_root in dst_root.parents or dst_root in src_root.parents:
        raise ValueError(
            f"安全保护：output_dir ({dst_root}) 不能与 input_dir ({src_root}) 相同或互相包含！"
        )
    if not (0.05 <= val_ratio <= 0.5):
        raise ValueError(f"val_ratio 建议在 [0.05, 0.5] 之间，当前为 {val_ratio}")

    rng = random.Random(seed)
    plan: dict[str, tuple[list[Path], list[Path]]] = {}
    summary: dict[str, dict[str, int]] = {}
    total_train = 0
    total_val = 0

    # 先完成全量盘点与划分计划，任何校验失败都不会破坏已有的 output_dir
    for cls_name in CLASS_NAMES:
        cls_dir = src_root / cls_name
        files = (
            sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if cls_dir.is_dir()
            else []
        )
        rng.shuffle(files)

        n_total = len(files)
        if n_total <= 1:
            n_val = 0
        else:
            n_val = max(1, int(round(n_total * val_ratio)))
            if n_val >= n_total:
                n_val = n_total - 1

        val_files = files[:n_val]
        train_files = files[n_val:]
        plan[cls_name] = (train_files, val_files)
        summary[cls_name] = {"total": n_total, "train": len(train_files), "val": len(val_files)}
        total_train += len(train_files)
        total_val += len(val_files)

    if total_train == 0 or total_val == 0:
        raise RuntimeError(
            f"样本数量不足，无法构成有效的 train/val 划分（train={total_train}, val={total_val}）。"
            "请至少为各类标注若干张样本后再打包！"
        )

    # 先在临时目录生成并打 zip，全部成功后再替换目标目录与目标 zip
    staging_dir = dst_root.parent / f".{dst_root.name}_staging_{seed}"
    tmp_zip = zip_dst.with_suffix(zip_dst.suffix + ".tmp")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    try:
        for split in ("train", "val"):
            for cls_name in CLASS_NAMES:
                (staging_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

        for cls_name, (train_files, val_files) in plan.items():
            for p in train_files:
                shutil.copy2(p, staging_dir / "train" / cls_name / p.name)
            for p in val_files:
                shutil.copy2(p, staging_dir / "val" / cls_name / p.name)

        zip_dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(staging_dir.rglob("*")):
                if file_path.is_file():
                    arcname = file_path.relative_to(staging_dir).as_posix()
                    zf.write(file_path, arcname=arcname)

        if dst_root.exists():
            shutil.rmtree(dst_root)
        staging_dir.rename(dst_root)
        tmp_zip.replace(zip_dst)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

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

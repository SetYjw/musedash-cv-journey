"""V0 极速键盘分拣打标工具：单手快捷键将待标注切片归入 4 类文件夹，支持撤销与断点续标。

用法示例：
    python scripts/04_quick_labeler.py --input-dir data/unlabeled --output-dir data/labeled

单手快捷键：
    0 : empty（空窗 / 纯背景）
    1 : hit（普通击打目标，含连打头）
    2 : gear（齿轮障碍）
    3 : hold（长按音符，含头与持续段）
    d : 丢弃模糊/过渡/切场无效帧（移入 _discarded/，可撤销）
    z : 撤销上一张（将刚移走的图片移回待标注队列）
    s : 暂时跳过当前张（保留在原目录，下一轮再看）
    q : 保存进度并退出（已标注文件均已实时移动，下次重新运行自动断点续标）
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.interfaces import CLASS_NAMES

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _count_labeled(output_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cls_name in CLASS_NAMES:
        cls_dir = output_dir / cls_name
        counts[cls_name] = len(_list_images(cls_dir)) if cls_dir.exists() else 0
    discard_dir = output_dir / "_discarded"
    counts["discarded"] = len(_list_images(discard_dir)) if discard_dir.exists() else 0
    return counts


def _render_panel(
    img_bgr: np.ndarray,
    filename: str,
    remaining: int,
    counts: dict[str, int],
    last_action: str,
) -> np.ndarray:
    canvas = np.full((520, 620, 3), 28, dtype=np.uint8)

    # 中央放大显示当前 ROI 切片（320x320）
    zoom = cv2.resize(img_bgr, (300, 300), interpolation=cv2.INTER_NEAREST)
    canvas[80:380, 30:330] = zoom
    cv2.rectangle(canvas, (30, 80), (330, 380), (190, 190, 190), 2)
    # 中心参考十字
    cv2.line(canvas, (180, 80), (180, 380), (70, 70, 70), 1)
    cv2.line(canvas, (30, 230), (330, 230), (70, 70, 70), 1)

    # 顶部标题与文件名
    cv2.putText(canvas, f"File: {filename[:44]}", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Remaining in queue: {remaining}   |   Last: {last_action}",
        (24, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (130, 230, 255),
        1,
        cv2.LINE_AA,
    )

    # 右侧实时类别统计面板
    total_labeled = sum(counts[c] for c in CLASS_NAMES)
    cv2.putText(canvas, "Labeled Stats", (360, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 120), 2, cv2.LINE_AA)
    colors = {
        "empty": (180, 180, 180),
        "hit": (100, 230, 120),
        "gear": (90, 120, 255),
        "hold": (255, 200, 80),
    }
    for idx, cls_name in enumerate(CLASS_NAMES):
        c_val = counts[cls_name]
        pct = (100.0 * c_val / total_labeled) if total_labeled > 0 else 0.0
        y = 148 + idx * 42
        cv2.putText(
            canvas,
            f"[{idx}] {cls_name:<6}: {c_val:4d} ({pct:4.1f}%)",
            (360, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            colors[cls_name],
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"Total Labeled: {total_labeled}",
        (360, 326),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Discarded [d]: {counts['discarded']}",
        (360, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (160, 160, 160),
        1,
        cv2.LINE_AA,
    )

    # 底部快捷键提示条
    cv2.line(canvas, (24, 405), (596, 405), (75, 75, 75), 1)
    cv2.putText(
        canvas,
        "Keys:  [0] empty   [1] hit   [2] gear   [3] hold",
        (24, 442),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (140, 255, 160),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Tools: [d] discard   [z] undo last   [s] skip   [q/ESC] save & quit",
        (24, 482),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Muse Dash 极速键盘分拣打标工具")
    parser.add_argument("--input-dir", type=str, default="data/unlabeled", help="待标注切片目录")
    parser.add_argument("--output-dir", type=str, default="data/labeled", help="已分类输出根目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"待标注目录不存在: {input_dir.resolve()}。请先运行 scripts/03_slice_video.py 抽取切片！"
        )

    for cls_name in (*CLASS_NAMES, "_discarded"):
        (output_dir / cls_name).mkdir(parents=True, exist_ok=True)

    queue = _list_images(input_dir)
    if not queue:
        print(f"[Labeler] {input_dir} 中已没有待标注图片！当前已标注统计: {_count_labeled(output_dir)}")
        return

    # 撤销栈：记录 (原始路径, 目标路径, 类别名)
    history: list[tuple[Path, Path, str]] = []
    idx = 0
    last_action = "Ready"
    win_name = "MuseDash Quick Labeler (0/1/2/3/d/z/q)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    try:
        while idx < len(queue):
            img_path = queue[idx]
            if not img_path.exists():
                idx += 1
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[Labeler] 跳过损坏图片: {img_path.name}")
                idx += 1
                continue

            counts = _count_labeled(output_dir)
            panel = _render_panel(
                img_bgr=img,
                filename=img_path.name,
                remaining=len(queue) - idx,
                counts=counts,
                last_action=last_action,
            )
            cv2.imshow(win_name, panel)
            key = cv2.waitKey(0) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                print("[Labeler] 已保存当前分拣进度并退出（下次运行将自动继续剩余图片）。")
                break
            elif key in (ord("0"), ord("1"), ord("2"), ord("3")):
                cls_id = key - ord("0")
                cls_name = CLASS_NAMES[cls_id]
                dst = output_dir / cls_name / img_path.name
                shutil.move(str(img_path), str(dst))
                history.append((img_path, dst, cls_name))
                last_action = f"-> {cls_name}"
                idx += 1
            elif key in (ord("d"), ord("D")):
                dst = output_dir / "_discarded" / img_path.name
                shutil.move(str(img_path), str(dst))
                history.append((img_path, dst, "_discarded"))
                last_action = "-> discarded"
                idx += 1
            elif key in (ord("s"), ord("S")):
                last_action = "skipped"
                idx += 1
            elif key in (ord("z"), ord("Z")):
                if not history:
                    last_action = "nothing to undo"
                    continue
                orig_path, moved_path, prev_cls = history.pop()
                if moved_path.exists():
                    shutil.move(str(moved_path), str(orig_path))
                # 将撤回的文件插回当前指针位置重新标注
                if idx > 0 and queue[idx - 1] == orig_path:
                    idx -= 1
                else:
                    queue.insert(idx, orig_path)
                last_action = f"UNDO ({prev_cls})"
    finally:
        cv2.destroyAllWindows()

    final_counts = _count_labeled(output_dir)
    print(f"[Labeler] 结束统计: {final_counts}")
    print(
        "[下一步] 打包数据集供 Colab 训练: "
        f"python scripts/05_pack_dataset.py --input-dir {args.output_dir} --output-dir data/dataset --zip-path data/dataset.zip"
    )


if __name__ == "__main__":
    main()

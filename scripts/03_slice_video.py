"""V0 录屏抽帧切片工具：按固定帧间隔从游戏录屏中裁剪上下判定窗切片到待标注目录。

用法示例：
    python scripts/03_slice_video.py --video data/raw_videos/song01.mp4 --config configs/v0_capture.yaml --every-n-frames 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.interfaces import ROIBox
from src.utils.config import load_capture_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 Muse Dash 录屏按帧间隔裁剪上下判定窗切片")
    parser.add_argument("--video", type=str, required=True, help="录屏视频路径（如 data/raw_videos/demo.mp4）")
    parser.add_argument("--config", type=str, default="configs/v0_capture.yaml", help="含 ROI 坐标的配置文件")
    parser.add_argument("--output-dir", type=str, default="data/unlabeled", help="待标注切片输出目录")
    parser.add_argument("--every-n-frames", type=int, default=6, help="每隔多少帧抽取一次（60fps 下 6≈每秒 10 次）")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理的采样帧数（0 表示不限制）")
    parser.add_argument("--start-sec", type=float, default=0.0, help="跳过开头片头/选歌界面的秒数")
    parser.add_argument(
        "--min-diff",
        type=float,
        default=0.0,
        help="可选去重：与上一张同轨切片平均像素差低于该值则跳过（默认 0 不跳过，可试 2.5 减少重复空帧）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"录屏文件不存在: {video_path.resolve()}")

    cfg = load_capture_config(args.config)
    exp_w = int(cfg["window"]["expected_width"])
    exp_h = int(cfg["window"]["expected_height"])
    upper_roi = ROIBox.from_dict(cfg["roi"]["upper"])
    lower_roi = ROIBox.from_dict(cfg["roi"]["lower"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频文件: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Slice] 视频: {video_path.name} | 分辨率: {vid_w}x{vid_h} | FPS: {fps:.1f} | 总帧数: {total_frames}")
    if (vid_w, vid_h) != (exp_w, exp_h):
        print(f"[Slice] 注意：视频尺寸与标定配置 {exp_w}x{exp_h} 不一致，抽帧时将自动缩放至 {exp_w}x{exp_h} 对齐 ROI。")

    start_frame = int(max(0.0, args.start_sec) * fps)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    stem = video_path.stem
    frame_idx = start_frame
    sampled_frames = 0
    saved_crops = 0
    prev_crops: dict[str, np.ndarray | None] = {"upper": None, "lower": None}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if (frame_idx - start_frame) % max(1, args.every_n_frames) == 0:
                if (frame.shape[1], frame.shape[0]) != (exp_w, exp_h):
                    frame = cv2.resize(frame, (exp_w, exp_h), interpolation=cv2.INTER_AREA)

                for lane, roi in (("upper", upper_roi), ("lower", lower_roi)):
                    crop = roi.crop(frame)
                    if args.min_diff > 0 and prev_crops[lane] is not None:
                        diff = float(np.abs(crop.astype(np.float32) - prev_crops[lane].astype(np.float32)).mean())
                        if diff < args.min_diff:
                            continue
                    prev_crops[lane] = crop
                    out_name = f"{stem}_f{frame_idx:06d}_{lane}.png"
                    cv2.imwrite(str(out_dir / out_name), crop)
                    saved_crops += 1

                sampled_frames += 1
                if args.max_frames > 0 and sampled_frames >= args.max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    print(f"[Slice] 完成！共采样 {sampled_frames} 帧，导出 {saved_crops} 张待标注切片 -> {out_dir.resolve()}")
    print(f"[下一步] 运行极速分拣工具: python scripts/04_quick_labeler.py --input-dir {args.output_dir} --output-dir data/labeled")


if __name__ == "__main__":
    main()

"""V0 交互式 ROI 标定工具：实时预览 1280x720 游戏画面，微调上下判定窗并一键写回 YAML。

用法示例：
    python scripts/01_calibrate_roi.py --config configs/v0_capture.yaml
    # 也可以用一张游戏截图离线标定：
    python scripts/01_calibrate_roi.py --config configs/v0_capture.yaml --image screenshot.png

快捷键说明（预览窗口获得焦点时）：
    Tab / 1 / 2   : 切换当前调整的判定窗（上轨 / 下轨）
    W / A / S / D : 移动当前判定窗（同时支持方向键，若系统映射正常）
    I / J / K / L : 精细 1px 移动（微调像素级对齐）
    + / - 或 ] / [: 增大 / 减小正方形判定窗边长（步长 8px，如 64 <-> 96）
    Shift / Space : 切换普通移动步长（4px <-> 16px）
    R             : 重新查找 Muse Dash 游戏窗口坐标
    Enter / C     : 将当前 ROI 坐标写回 configs/v0_capture.yaml
    Q / ESC       : 退出标定工具
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 确保直接运行 `python scripts/xxx.py` 时能找到根目录的 src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.interfaces import ROIBox
from src.io.screen_capture import WindowScreenCapture
from src.utils.config import load_capture_config, save_yaml


def _clamp_box(box: ROIBox, frame_w: int, frame_h: int) -> ROIBox:
    w = max(32, min(box.width, min(frame_w, frame_h)))
    h = max(32, min(box.height, min(frame_w, frame_h)))
    x = max(0, min(box.x, frame_w - w))
    y = max(0, min(box.y, frame_h - h))
    return ROIBox(x=x, y=y, width=w, height=h)


def _draw_overlay(
    frame_bgr: np.ndarray,
    upper: ROIBox,
    lower: ROIBox,
    active_lane: str,
    step: int,
    saved_msg: str,
) -> np.ndarray:
    canvas = frame_bgr.copy()

    for lane, box, color in (
        ("upper", upper, (0, 220, 255)),  # 黄色：上轨
        ("lower", lower, (255, 160, 40)),  # 蓝色：下轨
    ):
        is_active = lane == active_lane
        thickness = 3 if is_active else 2
        cv2.rectangle(
            canvas,
            (box.x, box.y),
            (box.x + box.width, box.y + box.height),
            color,
            thickness,
        )
        # 中心十字线，方便精确对齐游戏判定圈中心
        cx = box.x + box.width // 2
        cy = box.y + box.height // 2
        cv2.drawMarker(canvas, (cx, cy), color, cv2.MARKER_CROSS, 14, 1)

        tag = f"{lane.upper()} ({box.x},{box.y}) {box.width}x{box.height}"
        if is_active:
            tag = ">> " + tag + " <<"
        cv2.putText(
            canvas,
            tag,
            (box.x, max(22, box.y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    # 顶部半透明帮助栏
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 72), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    line1 = (
        f"Active: [{active_lane.upper()}] | Step: {step}px | "
        "Switch: [1/2/Tab] | Move: [WASD / Arrows] | Fine(1px): [IJKL] | Size: [[ / ]]"
    )
    line2 = f"Step Toggle: [Space] | Re-find Window: [R] | SAVE YAML: [Enter/C] | Quit: [Q/ESC]  {saved_msg}"
    cv2.putText(canvas, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 140), 1, cv2.LINE_AA)

    # 右上角放大预览两个 ROI 切片（方便看清判定圈边缘）
    preview_size = 128
    h, w = canvas.shape[:2]
    if w >= preview_size * 2 + 40 and h >= preview_size + 100:
        for idx, (label, box, color) in enumerate(
            (("UPPER", upper, (0, 220, 255)), ("LOWER", lower, (255, 160, 40)))
        ):
            crop = box.crop(frame_bgr)
            zoom = cv2.resize(crop, (preview_size, preview_size), interpolation=cv2.INTER_NEAREST)
            px = w - (2 - idx) * (preview_size + 12)
            py = 84
            canvas[py : py + preview_size, px : px + preview_size] = zoom
            cv2.rectangle(canvas, (px, py), (px + preview_size, py + preview_size), color, 2)
            cv2.putText(
                canvas,
                label,
                (px + 4, py + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Muse Dash 交互式上下判定窗 ROI 标定工具")
    parser.add_argument("--config", type=str, default="configs/v0_capture.yaml", help="配置文件路径")
    parser.add_argument("--image", type=str, default="", help="可选：使用静态截图代替实时截屏")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_capture_config(args.config)

    upper = ROIBox.from_dict(cfg["roi"]["upper"])
    lower = ROIBox.from_dict(cfg["roi"]["lower"])
    active_lane = "upper"
    step = 8
    saved_msg = ""

    static_frame: np.ndarray | None = None
    capture: WindowScreenCapture | None = None

    if args.image:
        static_frame = cv2.imread(args.image)
        if static_frame is None:
            raise FileNotFoundError(f"无法读取静态截图: {args.image}")
        print(f"[Calibrate] 离线截图模式: {args.image} ({static_frame.shape[1]}x{static_frame.shape[0]})")
    else:
        win_cfg = cfg["window"]
        capture = WindowScreenCapture(
            title_keyword=win_cfg["title_keyword"],
            expected_width=int(win_cfg["expected_width"]),
            expected_height=int(win_cfg["expected_height"]),
        )
        print(f"[Calibrate] 实时捕获区域: {capture.region}")

    win_name = "MuseDash ROI Calibrator (Press Enter/C to Save, Q to Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            if static_frame is not None:
                frame = static_frame
            else:
                assert capture is not None
                frame, _ = capture.grab()

            fh, fw = frame.shape[:2]
            upper = _clamp_box(upper, fw, fh)
            lower = _clamp_box(lower, fw, fh)

            vis = _draw_overlay(frame, upper, lower, active_lane, step, saved_msg)
            cv2.imshow(win_name, vis)

            key = cv2.waitKeyEx(16)
            if key == -1:
                continue

            saved_msg = ""
            low_key = key & 0xFF
            dx, dy, dsize = 0, 0, 0

            if low_key in (ord("q"), ord("Q"), 27):  # Q 或 ESC
                break
            elif low_key in (ord("1"),):
                active_lane = "upper"
            elif low_key in (ord("2"),):
                active_lane = "lower"
            elif low_key == 9:  # Tab
                active_lane = "lower" if active_lane == "upper" else "upper"
            elif low_key == ord(" "):
                step = 16 if step == 4 else 4
            elif low_key in (ord("r"), ord("R")) and capture is not None:
                capture.refresh_window_region()
                saved_msg = "[Window Refreshed]"
            elif low_key in (ord("w"), ord("W")) or key in (2490368, 65362):  # W / Up
                dy = -step
            elif low_key in (ord("s"), ord("S")) or key in (2621440, 65364):  # S / Down
                dy = step
            elif low_key in (ord("a"), ord("A")) or key in (2424832, 65361):  # A / Left
                dx = -step
            elif low_key in (ord("d"), ord("D")) or key in (2555904, 65363):  # D / Right
                dx = step
            elif low_key in (ord("i"), ord("I")):
                dy = -1
            elif low_key in (ord("k"), ord("K")):
                dy = 1
            elif low_key in (ord("j"), ord("J")):
                dx = -1
            elif low_key in (ord("l"), ord("L")):
                dx = 1
            elif low_key in (ord("]"), ord("="), ord("+")):
                dsize = 8
            elif low_key in (ord("["), ord("-"), ord("_")):
                dsize = -8
            elif low_key in (13, ord("c"), ord("C")):  # Enter 或 C 保存
                cfg["roi"]["size"] = upper.width
                cfg["roi"]["upper"] = upper.to_dict()
                cfg["roi"]["lower"] = lower.to_dict()
                save_yaml(cfg, args.config)
                saved_msg = f"[SAVED -> {args.config}]"
                print(f"[Calibrate] 已写入 {args.config}: upper={upper.to_dict()}, lower={lower.to_dict()}")

            if dx or dy or dsize:
                target = upper if active_lane == "upper" else lower
                updated = ROIBox(
                    x=target.x + dx,
                    y=target.y + dy,
                    width=target.width + dsize,
                    height=target.height + dsize,
                )
                updated = _clamp_box(updated, fw, fh)
                if active_lane == "upper":
                    upper = updated
                    if dsize:
                        lower = _clamp_box(
                            ROIBox(lower.x, lower.y, updated.width, updated.height), fw, fh
                        )
                else:
                    lower = updated
                    if dsize:
                        upper = _clamp_box(
                            ROIBox(upper.x, upper.y, updated.width, updated.height), fw, fh
                        )
    finally:
        if capture is not None:
            capture.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

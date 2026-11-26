"""V0 物理链路验通脚本：测量本地截屏 FPS / 延迟，并可选测试底层按键注入。

用法示例：
    # 1. 仅测截屏 FPS 与单帧耗时（安全无按键）
    python scripts/02_test_io_latency.py --config configs/v0_capture.yaml --frames 200

    # 2. 同时测试底层 SendInput 按键（请在 3 秒倒计时内把光标点进记事本或游戏窗口）
    python scripts/02_test_io_latency.py --config configs/v0_capture.yaml --frames 120 --test-keys
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.interfaces import ROIBox
from src.io.input_driver import InputDriver
from src.io.screen_capture import WindowScreenCapture
from src.utils.config import load_capture_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V0 截屏与模拟按键物理链路验通脚本")
    parser.add_argument("--config", type=str, default="configs/v0_capture.yaml")
    parser.add_argument("--frames", type=int, default=200, help="连续抓取测试帧数")
    parser.add_argument("--test-keys", action="store_true", help="是否附带测试真实按键注入（默认关闭）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_capture_config(args.config)
    win_cfg = cfg["window"]
    upper_roi = ROIBox.from_dict(cfg["roi"]["upper"])
    lower_roi = ROIBox.from_dict(cfg["roi"]["lower"])

    print("=" * 66)
    print("Muse Dash V0 物理链路验通测试")
    print("=" * 66)

    with WindowScreenCapture(
        title_keyword=win_cfg["title_keyword"],
        expected_width=int(win_cfg["expected_width"]),
        expected_height=int(win_cfg["expected_height"]),
    ) as cap:
        print(f"[1/2] 开始连续截屏测试（{args.frames} 帧），区域: {cap.region} ...")
        # 预热 10 帧
        for _ in range(10):
            cap.grab()

        grab_latencies_ms: list[float] = []
        t_start = time.perf_counter()
        last_shape = None
        for _ in range(args.frames):
            t0 = time.perf_counter()
            frame, _ = cap.grab()
            _ = upper_roi.crop(frame)
            _ = lower_roi.crop(frame)
            grab_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            last_shape = frame.shape
        elapsed_s = time.perf_counter() - t_start

    arr = np.asarray(grab_latencies_ms, dtype=np.float64)
    fps = args.frames / max(elapsed_s, 1e-6)
    print(f"  画面分辨率   : {last_shape}")
    print(f"  平均截屏 FPS : {fps:.1f} FPS（目标 >= 60 FPS）")
    print(f"  单帧耗时均值 : {arr.mean():.2f} ms")
    print(f"  单帧耗时 P50 : {np.percentile(arr, 50):.2f} ms")
    print(f"  单帧耗时 P95 : {np.percentile(arr, 95):.2f} ms")
    if fps < 50:
        print("  [提示] FPS 低于 50，请检查是否开启了多余录屏软件，或确认游戏分辨率已设为 1280x720 窗口化。")
    else:
        print("  [通过] 截屏延迟达标，完全满足 V1 实机推理需求！")

    if not args.test_keys:
        print("\n[2/2] 未指定 --test-keys，跳过按键注入测试。")
        print("      如需验证 SendInput 底层按键，请打开一个空白记事本并运行：")
        print(f"      python scripts/02_test_io_latency.py --config {args.config} --test-keys")
        return

    upper_key = cfg["input"]["upper_key"]
    lower_key = cfg["input"]["lower_key"]
    tap_ms = float(cfg["input"].get("tap_duration_ms", 28.0))
    print(f"\n[2/2] 即将发送模拟按键：上轨='{upper_key}' × 3 次，下轨='{lower_key}' × 3 次。")
    print("      请在 3 秒内点击一个空白记事本窗口（或 Muse Dash 练习界面）...")
    for sec in (3, 2, 1):
        print(f"      倒计时 {sec}...")
        time.sleep(1.0)

    with InputDriver(dry_run=False) as driver:
        for idx in range(3):
            t0 = time.perf_counter()
            driver.tap(upper_key, duration_ms=tap_ms, blocking=True)
            t1 = time.perf_counter()
            print(f"      已触发上轨 '{upper_key}' (#{idx + 1}), 耗时 {(t1 - t0) * 1000:.1f} ms")
            time.sleep(0.15)
            driver.tap(lower_key, duration_ms=tap_ms, blocking=True)
            print(f"      已触发下轨 '{lower_key}' (#{idx + 1})")
            time.sleep(0.15)

    print("[完成] 按键注入测试结束，所有按键均已安全释放。")


if __name__ == "__main__":
    main()

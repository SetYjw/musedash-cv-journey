"""V1 本地 RTX 4080 实机推理与按键控制主程序（内置 --dry-run 调试窗与全局急停热键）。

强烈建议首次运行加 `--dry-run`：只看实时预测与延迟，不发送真实按键！

用法示例：
    # 1. 安全观察模式（推荐先跑这个，核对上下轨预测与单帧耗时）
    python scripts/run_ai.py --capture-config configs/v0_capture.yaml --train-config configs/v1_train.yaml --checkpoint checkpoints/v1_baseline/best.pth --dry-run

    # 2. 实机接管模式（按 F12 全局一键急停并立即松开所有按键）
    python scripts/run_ai.py --capture-config configs/v0_capture.yaml --train-config configs/v1_train.yaml --checkpoint checkpoints/v1_baseline/best.pth

    # 3. 无游戏/无权重快速链路验证（合成帧 + 未训练随机权重）
    python scripts/run_ai.py --dry-run --mock --use-solution --max-frames 30 --no-gui
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.controller.v1_rule_controller import V1RuleController
from src.engine.evaluator import WindowClassifierPerception
from src.interfaces import CLASS_NAMES, KeyActions, PerceptionResult, ROIBox
from src.io.input_driver import EmergencyStopMonitor, InputDriver
from src.io.screen_capture import MockCaptureProvider, WindowScreenCapture
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_capture_config, load_train_config


def _build_overlay(
    frame_bgr: np.ndarray,
    upper_roi: ROIBox,
    lower_roi: ROIBox,
    perc: PerceptionResult,
    actions: KeyActions,
    total_ms: float,
    dry_run: bool,
    stop_key: str,
) -> np.ndarray:
    import cv2

    panel = np.full((300, 480, 3), 24, dtype=np.uint8)
    mode_text = "DRY-RUN (NO KEYS)" if dry_run else "LIVE CONTROL (KEYS ACTIVE)"
    mode_color = (80, 230, 255) if dry_run else (80, 110, 255)

    cv2.putText(panel, mode_text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, mode_color, 2, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"Inf: {perc.inference_ms:4.2f}ms | Loop: {total_ms:4.2f}ms | Stop: [{stop_key.upper()}]",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    cls_colors = {
        "empty": (160, 160, 160),
        "hit": (100, 240, 120),
        "gear": (80, 110, 255),
        "hold": (255, 200, 80),
    }

    for row_idx, (lane_label, roi, pred) in enumerate(
        (("UPPER", upper_roi, perc.upper), ("LOWER", lower_roi, perc.lower))
    ):
        y0 = 76 + row_idx * 96
        crop = cv2.resize(roi.crop(frame_bgr), (80, 80), interpolation=cv2.INTER_NEAREST)
        panel[y0 : y0 + 80, 16:96] = crop
        color = cls_colors.get(pred.class_name, (255, 255, 255))
        cv2.rectangle(panel, (16, y0), (96, y0 + 80), color, 2)

        cv2.putText(
            panel,
            f"{lane_label}: {pred.class_name.upper():<5} ({pred.confidence * 100:4.1f}%)",
            (112, y0 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            color,
            2,
            cv2.LINE_AA,
        )
        prob_str = " ".join(f"{name[0]}:{p:.2f}" for name, p in zip(CLASS_NAMES, pred.probabilities, strict=False))
        cv2.putText(
            panel,
            prob_str,
            (112, y0 + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (195, 195, 195),
            1,
            cv2.LINE_AA,
        )

    act_text = (
        ", ".join(f"{a.action}({a.key})[{a.reason}]" for a in actions.actions)
        if actions.actions
        else "idle"
    )
    cv2.putText(
        panel,
        f"Actions: {act_text[:52]}",
        (16, 286),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 255, 160),
        1,
        cv2.LINE_AA,
    )
    return panel


def run_ai_loop(
    capture_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    dry_run: bool = True,
    use_mock_capture: bool = False,
    use_solution: bool = False,
    max_frames: int = 0,
    show_gui: bool = True,
    device_override: str = "",
) -> dict[str, Any]:
    """执行 V1 实时采集 -> 感知 -> 规则决策 -> 按键执行主循环。"""
    if use_solution:
        from solutions.data.transforms import build_eval_transform
        from solutions.models.simple_cnn import build_model
    else:
        from src.data.transforms import build_eval_transform
        from src.models.simple_cnn import build_model

    # 实机模式安全前置校验：拒绝在无有效权重、--mock 或按键冲突时发送真实键盘事件
    upper_key = str(capture_cfg["input"]["upper_key"]).lower().strip()
    lower_key = str(capture_cfg["input"]["lower_key"]).lower().strip()
    stop_key = str(capture_cfg["input"].get("emergency_stop_key", "f12")).lower().strip()
    if upper_key == lower_key:
        raise ValueError(f"上下轨按键不能相同，当前均为 '{upper_key}'")
    if stop_key in (upper_key, lower_key):
        raise ValueError(f"急停键 '{stop_key}' 不能与游戏轨道按键冲突！")

    if not dry_run:
        if use_mock_capture:
            raise ValueError("安全保护：--mock 合成画面模式仅允许配合 --dry-run 使用，禁止发送真实按键！")
        if not checkpoint_path or not Path(checkpoint_path).exists():
            raise FileNotFoundError(
                "安全保护：实机按键模式必须提供已训练好的 --checkpoint 权重文件！"
                "如仅需链路观察，请加 --dry-run 参数。"
            )

    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    image_size = int(train_cfg["data"]["image_size"])
    class_names = tuple(train_cfg["data"].get("class_names", CLASS_NAMES))

    model = build_model(train_cfg["model"], num_classes=len(class_names))
    if checkpoint_path and Path(checkpoint_path).exists():
        meta = load_checkpoint(checkpoint_path, model=model, map_location=device)
        print(
            f"[RunAI] 已加载模型权重: {checkpoint_path} "
            f"(epoch={meta['epoch']}, best_metric={meta['best_metric']:.4f})"
        )
    else:
        print("[RunAI] 提示：Dry-run 观察模式未加载权重，当前使用随机初始化参数（仅适合链路验证）。")

    eval_tf = build_eval_transform(image_size=image_size)
    upper_roi = ROIBox.from_dict(capture_cfg["roi"]["upper"])
    lower_roi = ROIBox.from_dict(capture_cfg["roi"]["lower"])

    perception = WindowClassifierPerception(
        model=model,
        transform=eval_tf,
        upper_roi=upper_roi,
        lower_roi=lower_roi,
        device=device,
        class_names=class_names,
    )
    controller = V1RuleController.from_capture_config(capture_cfg)

    win_cfg = capture_cfg["window"]
    target_fps = max(1.0, float(win_cfg.get("target_fps", 60)))
    frame_budget_s = 1.0 / target_fps

    capture = (
        MockCaptureProvider(
            width=int(win_cfg["expected_width"]),
            height=int(win_cfg["expected_height"]),
        )
        if use_mock_capture
        else WindowScreenCapture(
            title_keyword=win_cfg["title_keyword"],
            expected_width=int(win_cfg["expected_width"]),
            expected_height=int(win_cfg["expected_height"]),
            allow_fallback=dry_run,
        )
    )

    driver = InputDriver(dry_run=dry_run)
    # 急停回调直接调用 driver.emergency_stop()，原子禁发并释放所有键，防止主线程急停后“补刀”
    emergency = EmergencyStopMonitor(stop_key=stop_key, on_trigger=driver.emergency_stop)

    if show_gui:
        import cv2

        win_name = "MuseDash AI V1 Monitor (Press Q or F12 to Stop)"
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    print(
        f"[RunAI] 启动成功 | 设备={device} | 模式={'DRY-RUN (仅观察)' if dry_run else 'LIVE (真实按键)'} | "
        f"全局急停键={stop_key.upper()}"
    )

    frames_processed = 0
    total_actions = 0
    loop_times_ms: list[float] = []
    inf_times_ms: list[float] = []
    warned_unfocused = False

    emergency.start()
    try:
        while not emergency.triggered and not driver.stopped:
            t_loop_start = time.perf_counter()

            frame_bgr, ts_ms = capture.grab()
            perc = perception.predict(frame_bgr)

            # 实机模式下，若玩家切出了 Muse Dash 窗口（失焦），立即释放长按并暂停发键
            if not dry_run and not capture.is_window_foreground():
                if not warned_unfocused:
                    print("[RunAI] 检测到 Muse Dash 窗口未处于前台，已暂停发送按键并释放长按（切回游戏自动恢复）。")
                    warned_unfocused = True
                rel = controller.reset()
                if not rel.is_empty():
                    driver.execute(rel)
                driver.release_all()
                actions = KeyActions()
            else:
                if warned_unfocused:
                    print("[RunAI] Muse Dash 已回到前台，恢复实机控制。")
                    warned_unfocused = False
                actions = controller.decide(perc, ts_ms)
                if not actions.is_empty() and not emergency.triggered:
                    driver.execute(actions)
                    total_actions += len(actions.actions)

            loop_ms = (time.perf_counter() - t_loop_start) * 1000.0
            loop_times_ms.append(loop_ms)
            inf_times_ms.append(perc.inference_ms)
            frames_processed += 1

            if show_gui:
                import cv2

                panel = _build_overlay(
                    frame_bgr=frame_bgr,
                    upper_roi=upper_roi,
                    lower_roi=lower_roi,
                    perc=perc,
                    actions=actions,
                    total_ms=loop_ms,
                    dry_run=dry_run,
                    stop_key=stop_key,
                )
                cv2.imshow(win_name, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

            if max_frames > 0 and frames_processed >= max_frames:
                break

            # 按目标 FPS 做轻量节流，避免空转占满 CPU
            remain_s = frame_budget_s - (time.perf_counter() - t_loop_start)
            if remain_s > 0.001:
                time.sleep(remain_s)
    except KeyboardInterrupt:
        print("\n[RunAI] 收到 Ctrl+C，正在安全退出...")
    finally:
        emergency.stop()
        # 归位控制器状态并强制释放所有可能按住的按键
        release_actions = controller.reset()
        driver.execute(release_actions)
        driver.release_all()
        capture.close()
        if show_gui:
            import cv2

            cv2.destroyAllWindows()

    if emergency.triggered:
        print(f"[RunAI] 全局急停热键 [{stop_key.upper()}] 已触发，所有按键已立即释放！")

    mean_inf = float(np.mean(inf_times_ms)) if inf_times_ms else 0.0
    mean_loop = float(np.mean(loop_times_ms)) if loop_times_ms else 0.0
    print(
        f"[RunAI] 退出统计: 共处理 {frames_processed} 帧 | 触发动作 {total_actions} 次 | "
        f"平均推理 {mean_inf:.2f} ms | 平均整循环 {mean_loop:.2f} ms"
    )
    return {
        "frames_processed": frames_processed,
        "total_actions": total_actions,
        "mean_inference_ms": mean_inf,
        "mean_loop_ms": mean_loop,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Muse Dash V1 本地实机推理主程序")
    parser.add_argument("--capture-config", type=str, default="configs/v0_capture.yaml")
    parser.add_argument("--train-config", type=str, default="configs/v1_train.yaml")
    parser.add_argument("--checkpoint", type=str, default="", help="训练产出的 best.pth 路径")
    parser.add_argument("--dry-run", action="store_true", help="仅显示实时预测与耗时，不发送真实按键")
    parser.add_argument("--mock", action="store_true", help="使用随机合成帧代替真实窗口截屏（测试用）")
    parser.add_argument("--use-solution", action="store_true", help="使用 solutions/ 中的模型与预处理参考版")
    parser.add_argument("--max-frames", type=int, default=0, help="运行指定帧数后自动退出（0=一直运行）")
    parser.add_argument("--no-gui", action="store_true", help="关闭 OpenCV 监控小窗")
    parser.add_argument("--device", type=str, default="", help="指定推理设备：cuda | cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    capture_cfg = load_capture_config(args.capture_config)
    train_cfg = load_train_config(args.train_config)
    try:
        run_ai_loop(
            capture_cfg=capture_cfg,
            train_cfg=train_cfg,
            checkpoint_path=args.checkpoint or None,
            dry_run=args.dry_run,
            use_mock_capture=args.mock,
            use_solution=args.use_solution,
            max_frames=args.max_frames,
            show_gui=not args.no_gui,
            device_override=args.device,
        )
    except NotImplementedError as exc:
        print(f"\n[教学提示] 检测到未完成的脚手架：{exc}。可填完 TODO 或加 `--use-solution` 运行。")
        sys.exit(1)


if __name__ == "__main__":
    main()

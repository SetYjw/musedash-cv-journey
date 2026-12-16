"""统一实验日志封装：支持本地终端/JSONL + W&B / SwanLab 远程上报（离线自动降级）。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


class ExperimentLogger:
    """统一实验追踪器。

    - 始终在本地输出目录写入 `metrics.jsonl`，保证离线或断网也有完整实验记录。
    - 当 `backend` 设为 `"wandb"` 或 `"swanlab"` 时尝试初始化远程看板；
      若未安装依赖、未配置 API Key 或网络受限，则打印清晰提示并优雅降级到本地模式，绝不中断训练。
    """

    def __init__(
        self,
        backend: str = "none",
        project: str = "musedash-cv-journey",
        run_name: str = "",
        entity: str = "",
        config: dict[str, Any] | None = None,
        output_dir: str | Path = "checkpoints/default",
    ) -> None:
        self.requested_backend = (backend or "none").lower().strip()
        self.active_backend = "none"
        self.project = project
        self.run_name = run_name or f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        self.entity = entity
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.output_dir / "metrics.jsonl"
        self._remote_run: Any = None
        self._remote_module: Any = None

        self._init_remote(config or {})

    def _init_remote(self, config: dict[str, Any]) -> None:
        if self.requested_backend == "none":
            return

        if self.requested_backend == "wandb":
            try:
                import wandb  # type: ignore

                if not os.environ.get("WANDB_API_KEY") and os.environ.get("WANDB_MODE") != "offline":
                    print(
                        "[Logger] 未检测到 WANDB_API_KEY 环境变量，自动降级为本地 JSONL 日志。"
                        "（如需远程上报，请在 Colab Secrets 或终端设置 WANDB_API_KEY）"
                    )
                    return

                init_kwargs: dict[str, Any] = {
                    "project": self.project,
                    "name": self.run_name,
                    "config": config,
                }
                if self.entity:
                    init_kwargs["entity"] = self.entity
                self._remote_run = wandb.init(**init_kwargs)
                self._remote_module = wandb
                self.active_backend = "wandb"
                print(f"[Logger] 已连接 Weights & Biases (project={self.project}, run={self.run_name})")
            except Exception as exc:
                print(f"[Logger] W&B 初始化失败（{exc}），已自动降级为本地 JSONL 日志。")

        elif self.requested_backend == "swanlab":
            try:
                import swanlab  # type: ignore

                if not os.environ.get("SWANLAB_API_KEY"):
                    print(
                        "[Logger] 未检测到 SWANLAB_API_KEY 环境变量，自动降级为本地 JSONL 日志。"
                        "（如需远程上报，请设置 SWANLAB_API_KEY）"
                    )
                    return

                self._remote_run = swanlab.init(
                    project=self.project,
                    experiment_name=self.run_name,
                    config=config,
                )
                self._remote_module = swanlab
                self.active_backend = "swanlab"
                print(f"[Logger] 已连接 SwanLab (project={self.project}, run={self.run_name})")
            except Exception as exc:
                print(f"[Logger] SwanLab 初始化失败（{exc}），已自动降级为本地 JSONL 日志。")
        else:
            print(f"[Logger] 未知日志后端 '{self.requested_backend}'，使用本地 JSONL 日志。")

    def log_metrics(self, metrics: dict[str, float | int], step: int | None = None) -> None:
        """记录标量指标（始终先写本地 JSONL；远程上报异常时优雅降级，绝不中断训练）。"""
        record: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "step": step,
            **metrics,
        }
        with self.metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if self.active_backend in ("wandb", "swanlab") and self._remote_module is not None:
            try:
                self._remote_module.log(metrics, step=step)
            except Exception as exc:
                print(f"[Logger] 远程指标上报失败（{exc}），后续自动降级为纯本地 JSONL。")
                self.active_backend = "none"

    def log_image(self, key: str, image_path: str | Path, caption: str = "", step: int | None = None) -> None:
        """上报混淆矩阵或错例拼图等图像产物（失败时降级，不影响训练）。"""
        img_path = Path(image_path)
        if not img_path.exists():
            return

        if self.active_backend in ("wandb", "swanlab") and self._remote_module is not None:
            try:
                self._remote_module.log(
                    {key: self._remote_module.Image(str(img_path), caption=caption)},
                    step=step,
                )
            except Exception as exc:
                print(f"[Logger] 远程图片上报失败（{exc}），后续自动降级为纯本地 JSONL。")
                self.active_backend = "none"

    def finish(self) -> None:
        """结束远程实验会话并刷新缓冲（捕获异常避免掩盖训练主流程状态）。"""
        if self.active_backend in ("wandb", "swanlab") and self._remote_module is not None:
            try:
                self._remote_module.finish()
            except Exception as exc:
                print(f"[Logger] 远程会话关闭异常（可忽略）: {exc}")
            finally:
                self.active_backend = "none"

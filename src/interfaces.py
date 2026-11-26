"""V1 与 V2 共用的数据结构与三层解耦抽象基类。

架构分层说明：
1. CaptureProvider（采集层）：统一产出 (frame_bgr, timestamp_ms)
2. BasePerception（感知层）：统一接口 predict(frame_bgr) -> PerceptionResult
   - V1 实现：WindowClassifierPerception（上下固定 ROI 判定窗 4 分类）
   - V2 预留：TrackDetectorPerception（全轨道目标检测，通过 detections 字段扩展）
3. BaseController（控制决策层）：统一接口 decide(perception_result, timestamp_ms) -> KeyActions
   - V1 实现：V1RuleController（防抖、齿轮切轨、长按状态维持）
   - V2 预留：TTI 运动学调度状态机
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# V1 固定 4 分类映射（全仓库唯一权威定义）
CLASS_NAMES: tuple[str, ...] = ("empty", "hit", "gear", "hold")
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class ROIBox:
    """矩形感兴趣区域（像素坐标系，原点为游戏画面左上角）。"""

    x: int
    y: int
    width: int
    height: int

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """从 BGR/RGB 图像中安全裁剪该 ROI（自动做越界钳位）。"""
        if frame.ndim < 2:
            raise ValueError(f"Expected HxWxC or HxW frame, got shape={frame.shape}")
        h, w = frame.shape[:2]
        x1 = max(0, min(self.x, w - 1))
        y1 = max(0, min(self.y, h - 1))
        x2 = max(x1 + 1, min(self.x + self.width, w))
        y2 = max(y1 + 1, min(self.y + self.height, h))
        return frame[y1:y2, x1:x2].copy()

    def to_dict(self) -> dict[str, int]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ROIBox:
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )


@dataclass(frozen=True)
class LanePrediction:
    """单条轨道（上轨或下轨）的 4 分类预测结果。"""

    class_id: int
    class_name: str
    confidence: float
    probabilities: tuple[float, ...]


@dataclass
class PerceptionResult:
    """感知层统一输出。

    V1 使用 upper / lower 固定窗分类结果；
    V2 升级目标检测时，可直接使用预留的 detections 列表而无需改动上下游接口。
    """

    upper: LanePrediction
    lower: LanePrediction
    inference_ms: float = 0.0
    detections: list[dict[str, Any]] = field(default_factory=list)


ActionType = Literal["tap", "press", "release"]


@dataclass(frozen=True)
class KeyAction:
    """单条键盘控制指令。"""

    lane: Literal["upper", "lower"]
    key: str
    action: ActionType
    duration_ms: float = 0.0
    reason: str = ""


@dataclass
class KeyActions:
    """单帧决策产生的按键指令集合。"""

    actions: list[KeyAction] = field(default_factory=list)

    def is_empty(self) -> bool:
        return len(self.actions) == 0


class CaptureProvider(ABC):
    """采集层抽象基类：负责抓取一帧图像并打上单调递增毫秒时间戳。"""

    @abstractmethod
    def grab(self) -> tuple[np.ndarray, float]:
        """返回 (frame_bgr, timestamp_ms)。"""

    def close(self) -> None:
        """释放底层截屏句柄（可选覆盖）。"""

    def __enter__(self) -> CaptureProvider:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class BasePerception(ABC):
    """感知层抽象基类：接收整帧画面，输出结构化感知结果。"""

    @abstractmethod
    def predict(self, frame_bgr: np.ndarray) -> PerceptionResult:
        """对一帧 BGR 游戏画面进行感知推理。"""


class BaseController(ABC):
    """控制决策层抽象基类：根据当前帧感知结果与时间戳输出按键指令。"""

    @abstractmethod
    def decide(
        self,
        perception_result: PerceptionResult,
        timestamp_ms: float,
    ) -> KeyActions:
        """计算本帧应执行的键盘动作列表。"""

    @abstractmethod
    def reset(self) -> KeyActions:
        """清空内部状态并返回需要安全释放的按键动作。"""

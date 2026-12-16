"""Windows 局部窗口低延迟截屏封装。

设计说明（为什么这样写）：
1. 在初始化 `mss` 之前就先启用进程级 DPI 感知，防止 Windows 125%/150% 缩放造成截屏坐标整体偏移。
2. 保留游戏窗口句柄（`hwnd`），提供 `is_window_foreground()` 检查：
   因为 `SendInput` 会发往当前前台窗口，一旦玩家 Alt-Tab 切出游戏，实机控制必须立刻停发按键！
3. 默认采用 `mss`（零编译依赖，1280x720 局部抓取稳定 60+ FPS）。
   未来 V2 若追求 120-240 FPS，可基于 `CaptureProvider` 接口无缝新增 `dxcam` 实现。
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.interfaces import CaptureProvider

_DPI_INITIALIZED = False


def ensure_windows_dpi_awareness() -> None:
    """在创建任何截屏或窗口对象前启用 Windows DPI 感知，确保物理像素坐标一致。"""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or sys.platform != "win32":
        return
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    _DPI_INITIALIZED = True


@dataclass(frozen=True)
class WindowRect:
    left: int
    top: int
    width: int
    height: int
    hwnd: int = 0

    def to_mss_monitor(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }


def find_window_client_rect(title_keyword: str) -> WindowRect | None:
    """在 Windows 上按标题关键字查找可见窗口的客户区屏幕坐标（不含边框与标题栏）。"""
    if sys.platform != "win32":
        return None

    ensure_windows_dpi_awareness()
    user32 = ctypes.windll.user32

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    keyword_lower = title_keyword.lower()
    matched_hwnd: list[int] = []

    enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if keyword_lower in buf.value.lower():
            matched_hwnd.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    if not matched_hwnd:
        return None

    hwnd = matched_hwnd[0]
    rect = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None

    pt = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None

    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width <= 0 or height <= 0:
        return None

    return WindowRect(left=int(pt.x), top=int(pt.y), width=width, height=height, hwnd=hwnd)


class WindowScreenCapture(CaptureProvider):
    """基于 mss 的 Muse Dash 局部窗口截屏采集器。"""

    def __init__(
        self,
        title_keyword: str = "MuseDash",
        expected_width: int = 1280,
        expected_height: int = 720,
        fallback_region: WindowRect | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.title_keyword = title_keyword
        self.expected_width = expected_width
        self.expected_height = expected_height
        self._fallback_region = fallback_region
        self.allow_fallback = allow_fallback
        self._sct: Any = None
        self._region: WindowRect | None = None
        self.found_target_window: bool = False

        # 先设定 DPI 感知，再初始化 mss，确保屏幕坐标与窗口客户区坐标在同一像素系下
        ensure_windows_dpi_awareness()

        try:
            import mss  # type: ignore

            self._sct = mss.mss()
        except ImportError as exc:
            raise ImportError(
                "未安装 mss 截屏库。请先运行: pip install -r requirements-local.txt"
            ) from exc

        self.refresh_window_region()

    def refresh_window_region(self) -> WindowRect:
        """重新查找游戏窗口客户区；未找到时按 allow_fallback 决定回退或报错。"""
        rect = find_window_client_rect(self.title_keyword)
        if rect is not None:
            self.found_target_window = True
            if rect.width != self.expected_width or rect.height != self.expected_height:
                print(
                    f"[Capture] 警告：检测到窗口 '{self.title_keyword}' 客户区尺寸为 "
                    f"{rect.width}x{rect.height}，与配置预期 {self.expected_width}x{self.expected_height} 不一致！"
                    "请在 Muse Dash 中设为 1280x720 窗口化。"
                )
            self._region = rect
            return rect

        self.found_target_window = False
        if not self.allow_fallback:
            raise RuntimeError(
                f"未找到标题包含 '{self.title_keyword}' 的可见游戏窗口！"
                "请先启动 Muse Dash（1280x720 窗口化）后再开启实机控制模式。"
            )

        if self._fallback_region is not None:
            self._region = self._fallback_region
            return self._region

        print(
            f"[Capture] 未找到标题包含 '{self.title_keyword}' 的可见窗口，"
            f"将回退截取屏幕左上角 {self.expected_width}x{self.expected_height} 区域用于观察预览。"
        )
        self._region = WindowRect(0, 0, self.expected_width, self.expected_height, hwnd=0)
        return self._region

    def is_window_foreground(self) -> bool:
        """检查目标游戏窗口当前是否处于前台获焦状态（实机按键安全护栏）。"""
        if sys.platform != "win32" or self._region is None or self._region.hwnd == 0:
            return False
        fg = int(ctypes.windll.user32.GetForegroundWindow())
        return fg == self._region.hwnd

    @property
    def region(self) -> WindowRect:
        assert self._region is not None
        return self._region

    def grab(self) -> tuple[np.ndarray, float]:
        """抓取当前窗口区域，返回 (BGR 图像, 单调毫秒时间戳)。"""
        if self._sct is None or self._region is None:
            raise RuntimeError("截屏采集器尚未初始化或已关闭")
        raw = self._sct.grab(self._region.to_mss_monitor())
        # mss 返回 BGRA，切片去掉 Alpha 通道得到 OpenCV 标准的 BGR 视图
        frame_bgr = np.asarray(raw)[:, :, :3].copy()
        timestamp_ms = time.perf_counter() * 1000.0
        return frame_bgr, timestamp_ms

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


class MockCaptureProvider(CaptureProvider):
    """合成画面采集器：用于无游戏环境下的冒烟测试与 Dry-run 链路验证。"""

    def __init__(self, width: int = 1280, height: int = 720, seed: int = 42) -> None:
        self.width = width
        self.height = height
        self._rng = np.random.default_rng(seed)
        self._step = 0

    def is_window_foreground(self) -> bool:
        return False

    def grab(self) -> tuple[np.ndarray, float]:
        frame = self._rng.integers(0, 255, size=(self.height, self.width, 3), dtype=np.uint8)
        self._step += 1
        return frame, time.perf_counter() * 1000.0

"""Windows 局部窗口低延迟截屏封装。

默认采用 `mss`（纯跨平台接口、零编译依赖、在 1280x720 局部抓取下可稳定达到 60+ FPS）。
同时通过纯 ctypes 调用 Windows User32 API 自动定位 Muse Dash 窗口客户区（去掉标题栏和边框）。

备选后端说明（V2 才需要考虑）：
- 若未来希望追求 120-240 FPS 极低延迟桌面捕获，可安装 `dxcam`（基于 DXGI Desktop Duplication），
  然后继承 `CaptureProvider` 实现新的采集类即可，上层感知与控制代码无需任何修改。
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.interfaces import CaptureProvider


@dataclass(frozen=True)
class WindowRect:
    left: int
    top: int
    width: int
    height: int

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

    user32 = ctypes.windll.user32

    # 开启 Per-Monitor DPI 感知，避免 Windows 缩放（125%/150%）导致截图偏移
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass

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
            matched_hwnd.append(hwnd)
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

    return WindowRect(left=int(pt.x), top=int(pt.y), width=width, height=height)


class WindowScreenCapture(CaptureProvider):
    """基于 mss 的 Muse Dash 局部窗口截屏采集器。"""

    def __init__(
        self,
        title_keyword: str = "MuseDash",
        expected_width: int = 1280,
        expected_height: int = 720,
        fallback_region: WindowRect | None = None,
    ) -> None:
        self.title_keyword = title_keyword
        self.expected_width = expected_width
        self.expected_height = expected_height
        self._fallback_region = fallback_region
        self._sct: Any = None
        self._region: WindowRect | None = None

        try:
            import mss  # type: ignore

            self._sct = mss.mss()
        except ImportError as exc:
            raise ImportError(
                "未安装 mss 截屏库。请先运行: pip install -r requirements-local.txt"
            ) from exc

        self.refresh_window_region()

    def refresh_window_region(self) -> WindowRect:
        """重新查找游戏窗口客户区；未找到时回退到 fallback 或主屏左上角。"""
        rect = find_window_client_rect(self.title_keyword)
        if rect is not None:
            if rect.width != self.expected_width or rect.height != self.expected_height:
                print(
                    f"[Capture] 警告：检测到窗口 '{self.title_keyword}' 客户区尺寸为 "
                    f"{rect.width}x{rect.height}，与配置预期 {self.expected_width}x{self.expected_height} 不一致！"
                    "请在 Muse Dash 中设为 1280x720 窗口化。"
                )
            self._region = rect
            return rect

        if self._fallback_region is not None:
            self._region = self._fallback_region
            return self._region

        print(
            f"[Capture] 未找到标题包含 '{self.title_keyword}' 的可见窗口，"
            f"将回退截取屏幕左上角 {self.expected_width}x{self.expected_height} 区域用于预览。"
        )
        self._region = WindowRect(0, 0, self.expected_width, self.expected_height)
        return self._region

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

    def grab(self) -> tuple[np.ndarray, float]:
        frame = self._rng.integers(0, 255, size=(self.height, self.width, 3), dtype=np.uint8)
        self._step += 1
        return frame, time.perf_counter() * 1000.0

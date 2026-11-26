"""Windows 底层按键注入与全局一键急停模块。

设计要点：
1. 使用 Windows 原生 `SendInput` + 硬件扫描码（`KEYEVENTF_SCANCODE`），兼容 Muse Dash（Unity/DirectInput），
   不依赖易在游戏内失效的虚拟消息。
2. 内置所有已按下按键的跟踪集合，调用 `release_all()` 或退出上下文时强制抬起，避免长按卡死键盘。
3. 内置 `EmergencyStopMonitor`（默认 `F12` 或 `ESC`），触发后第一时间回调 `release_all()` 并终止推理循环。
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable

from src.interfaces import KeyAction, KeyActions

# 常用按键的硬件扫描码（Set 1 Scan Codes）
SCAN_CODES: dict[str, int] = {
    "esc": 0x01,
    "1": 0x02,
    "2": 0x03,
    "3": 0x04,
    "4": 0x05,
    "q": 0x10,
    "w": 0x11,
    "e": 0x12,
    "r": 0x13,
    "a": 0x1E,
    "s": 0x1F,
    "d": 0x20,
    "f": 0x21,
    "g": 0x22,
    "h": 0x23,
    "j": 0x24,
    "k": 0x25,
    "l": 0x26,
    "space": 0x39,
    "f12": 0x58,
}

# Windows 虚拟键码（用于全局急停轮询 GetAsyncKeyState）
VK_CODES: dict[str, int] = {
    "esc": 0x1B,
    "escape": 0x1B,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


if sys.platform == "win32":
    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_uint),
            ("time", ctypes.c_uint),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", ctypes.c_uint),
            ("wParamL", ctypes.c_ushort),
            ("wParamH", ctypes.c_ushort),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_uint),
            ("dwFlags", ctypes.c_uint),
            ("time", ctypes.c_uint),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("ki", _KEYBDINPUT),
            ("mi", _MOUSEINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_uint),
            ("union", _INPUT_UNION),
        ]


class InputDriver:
    """安全可控的按键注入器（支持 dry_run 空跑模式）。"""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._pressed_keys: set[str] = set()
        self._lock = threading.Lock()
        self._tap_timers: list[threading.Timer] = []

    def _send_scan_code(self, key: str, is_up: bool) -> None:
        key_norm = key.lower().strip()
        if key_norm not in SCAN_CODES:
            raise ValueError(f"暂未映射按键 '{key}' 的硬件扫描码，支持列表: {sorted(SCAN_CODES)}")

        if self.dry_run or sys.platform != "win32":
            return

        scan = SCAN_CODES[key_norm]
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if is_up else 0)
        inp = _INPUT(
            type=INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
            ),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def press(self, key: str) -> None:
        """按下并保持某键（幂等：若已处于按下状态不重复发送）。"""
        key_norm = key.lower().strip()
        with self._lock:
            if key_norm in self._pressed_keys:
                return
            self._send_scan_code(key_norm, is_up=False)
            self._pressed_keys.add(key_norm)

    def release(self, key: str) -> None:
        """释放某键。"""
        key_norm = key.lower().strip()
        with self._lock:
            if key_norm not in self._pressed_keys:
                return
            self._send_scan_code(key_norm, is_up=True)
            self._pressed_keys.discard(key_norm)

    def tap(self, key: str, duration_ms: float = 28.0, blocking: bool = False) -> None:
        """短按一次按键（默认非阻塞异步抬起，不拖慢主推理循环）。"""
        key_norm = key.lower().strip()
        with self._lock:
            self._send_scan_code(key_norm, is_up=False)
            self._pressed_keys.add(key_norm)

        delay_sec = max(0.005, duration_ms / 1000.0)
        if blocking:
            time.sleep(delay_sec)
            self.release(key_norm)
            return

        timer = threading.Timer(delay_sec, self.release, args=(key_norm,))
        timer.daemon = True
        with self._lock:
            self._tap_timers = [t for t in self._tap_timers if t.is_alive()]
            self._tap_timers.append(timer)
        timer.start()

    def execute(self, key_actions: KeyActions) -> None:
        """执行控制器产出的单帧按键指令列表。"""
        for act in key_actions.actions:
            self._execute_one(act)

    def _execute_one(self, act: KeyAction) -> None:
        if act.action == "tap":
            self.tap(act.key, duration_ms=act.duration_ms or 28.0)
        elif act.action == "press":
            self.press(act.key)
        elif act.action == "release":
            self.release(act.key)
        else:
            raise ValueError(f"未知按键动作类型: {act.action}")

    def release_all(self) -> None:
        """紧急释放所有当前处于按下状态的按键并取消待执行抬起定时器。"""
        with self._lock:
            for t in self._tap_timers:
                t.cancel()
            self._tap_timers.clear()
            for key_norm in list(self._pressed_keys):
                self._send_scan_code(key_norm, is_up=True)
            self._pressed_keys.clear()

    @property
    def pressed_keys(self) -> set[str]:
        with self._lock:
            return set(self._pressed_keys)

    def __enter__(self) -> InputDriver:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release_all()


class EmergencyStopMonitor:
    """全局急停热键监听器（默认 F12，同时兼容 ESC）。

    在 Windows 上直接通过后台轻线程轮询 `GetAsyncKeyState`，即使游戏全屏/前台获焦也能立即响应。
    """

    def __init__(
        self,
        stop_key: str = "f12",
        on_trigger: Callable[[], None] | None = None,
        poll_interval_s: float = 0.02,
    ) -> None:
        key_norm = stop_key.lower().strip()
        if key_norm not in VK_CODES:
            raise ValueError(f"急停键仅支持 {sorted(VK_CODES)}，收到 '{stop_key}'")
        self.stop_key = key_norm
        self.vk_code = VK_CODES[key_norm]
        self.on_trigger = on_trigger
        self.poll_interval_s = poll_interval_s
        self._stop_event = threading.Event()
        self._triggered = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def triggered(self) -> bool:
        return self._triggered.is_set()

    def start(self) -> None:
        if sys.platform != "win32":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._triggered.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        user32 = ctypes.windll.user32
        while not self._stop_event.is_set():
            state = user32.GetAsyncKeyState(self.vk_code)
            if state & 0x8000:
                self._triggered.set()
                if self.on_trigger is not None:
                    self.on_trigger()
                break
            time.sleep(self.poll_interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

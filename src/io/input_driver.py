"""Windows 底层按键注入与全局一键急停模块。

设计要点（为什么这样写）：
1. 使用 Windows 原生 `SendInput` + 硬件扫描码（`KEYEVENTF_SCANCODE`）：
   Muse Dash 基于 Unity/DirectInput，普通虚拟按键消息（如部分 pyautogui 封装）容易在游戏中被忽略，
   硬件扫描码模拟真实键盘按下，响应最稳。
2. 每键独立的「代次计数器（generation）+ 模式（tap/hold）」：
   防止短按 `tap()` 的异步抬起定时器，误把紧随其后的下一次 `tap()` 或 `press()`（长按）提前松开！
3. 原子急停闩锁（`emergency_stop()`）：
   按下急停键（默认 `F12`）时，在锁内先置 `_stopped = True` 再松开所有按键，
   确保主推理线程即使正巧算完本帧动作，也绝对无法在急停后再发出任何按键。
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
    """安全可控的按键注入器（支持 dry_run 空跑、代次防竞态与原子急停闩锁）。"""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._lock = threading.Lock()
        self._pressed_keys: set[str] = set()
        self._key_mode: dict[str, str] = {}  # key -> "tap" | "hold"
        self._key_gen: dict[str, int] = {}  # key -> 单调递增代次，防止旧 timer 误放新按键
        self._key_timers: dict[str, threading.Timer] = {}
        self._stopped = False

    def _send_scan_code(self, key: str, is_up: bool) -> bool:
        """发送底层扫描码，返回是否发送成功（供状态机决定是否更新本地按下记录）。"""
        key_norm = key.lower().strip()
        if key_norm not in SCAN_CODES:
            raise ValueError(f"暂未映射按键 '{key}' 的硬件扫描码，支持列表: {sorted(SCAN_CODES)}")

        if self.dry_run or sys.platform != "win32":
            return True

        scan = SCAN_CODES[key_norm]
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if is_up else 0)
        inp = _INPUT(
            type=INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=_KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
            ),
        )
        sent = ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            print(f"[InputDriver] 警告：SendInput({'UP' if is_up else 'DOWN'} '{key_norm}') 返回 {sent}，可能被系统权限拦截。")
            return False
        return True

    def _cancel_timer_locked(self, key_norm: str) -> None:
        old_timer = self._key_timers.pop(key_norm, None)
        if old_timer is not None:
            old_timer.cancel()

    def _release_tap_generation(self, key_norm: str, expected_gen: int) -> None:
        """仅当该键仍处于同一代 tap 状态时才抬起，绝不误放后续的 tap 或 hold。"""
        with self._lock:
            if self._key_gen.get(key_norm) != expected_gen:
                return
            if self._key_mode.get(key_norm) != "tap":
                return
            self._key_timers.pop(key_norm, None)
            if key_norm not in self._pressed_keys:
                self._key_mode.pop(key_norm, None)
                return
            if self._send_scan_code(key_norm, is_up=True):
                self._pressed_keys.discard(key_norm)
                self._key_mode.pop(key_norm, None)

    def press(self, key: str) -> None:
        """按下并保持某键（若之前有未结束的 tap，会自动接管为 hold 并取消旧抬起定时器）。"""
        key_norm = key.lower().strip()
        with self._lock:
            if self._stopped:
                return
            self._cancel_timer_locked(key_norm)
            self._key_gen[key_norm] = self._key_gen.get(key_norm, 0) + 1
            if key_norm in self._pressed_keys:
                # 已经处于按下态（如刚 tap 完转 hold），直接接管模式为 hold
                self._key_mode[key_norm] = "hold"
                return
            if self._send_scan_code(key_norm, is_up=False):
                self._pressed_keys.add(key_norm)
                self._key_mode[key_norm] = "hold"

    def release(self, key: str) -> None:
        """显式释放某键并令所有旧 tap 定时器失效。"""
        key_norm = key.lower().strip()
        with self._lock:
            self._cancel_timer_locked(key_norm)
            self._key_gen[key_norm] = self._key_gen.get(key_norm, 0) + 1
            if key_norm not in self._pressed_keys:
                self._key_mode.pop(key_norm, None)
                return
            if self._send_scan_code(key_norm, is_up=True):
                self._pressed_keys.discard(key_norm)
                self._key_mode.pop(key_norm, None)

    def tap(self, key: str, duration_ms: float = 28.0, blocking: bool = False) -> None:
        """短按一次按键（带代次保护；若键当前被 tap 占用会先补发一次抬起再产生新的按下沿）。"""
        key_norm = key.lower().strip()
        delay_sec = max(0.005, duration_ms / 1000.0)

        with self._lock:
            if self._stopped:
                return
            self._cancel_timer_locked(key_norm)
            new_gen = self._key_gen.get(key_norm, 0) + 1
            self._key_gen[key_norm] = new_gen

            # 若该键此前仍是按下态，先发送一次 UP 再 DOWN，确保游戏收到清晰的“新按下沿”
            if key_norm in self._pressed_keys:
                if self._send_scan_code(key_norm, is_up=True):
                    self._pressed_keys.discard(key_norm)

            if not self._send_scan_code(key_norm, is_up=False):
                return
            self._pressed_keys.add(key_norm)
            self._key_mode[key_norm] = "tap"

            if not blocking:
                timer = threading.Timer(
                    delay_sec,
                    self._release_tap_generation,
                    args=(key_norm, new_gen),
                )
                timer.daemon = True
                self._key_timers[key_norm] = timer
                timer.start()

        if blocking:
            time.sleep(delay_sec)
            self._release_tap_generation(key_norm, new_gen)

    def execute(self, key_actions: KeyActions) -> None:
        """执行控制器产出的单帧按键指令列表（急停触发后立即静默忽略）。"""
        for act in key_actions.actions:
            if self.stopped:
                break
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
        """释放所有当前处于按下状态的按键并取消所有待执行抬起定时器。"""
        with self._lock:
            for key_norm in list(self._key_timers.keys()):
                self._cancel_timer_locked(key_norm)
            for key_norm in list(self._pressed_keys):
                self._key_gen[key_norm] = self._key_gen.get(key_norm, 0) + 1
                if self._send_scan_code(key_norm, is_up=True):
                    self._pressed_keys.discard(key_norm)
                    self._key_mode.pop(key_norm, None)

    def emergency_stop(self) -> None:
        """原子急停：锁内立即禁发新按键并释放所有已按下键，杜绝多线程急停后“补刀”。"""
        with self._lock:
            self._stopped = True
            for key_norm in list(self._key_timers.keys()):
                self._cancel_timer_locked(key_norm)
            for key_norm in list(self._pressed_keys):
                self._key_gen[key_norm] = self._key_gen.get(key_norm, 0) + 1
                if self._send_scan_code(key_norm, is_up=True):
                    self._pressed_keys.discard(key_norm)
                    self._key_mode.pop(key_norm, None)

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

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

    在 Windows 上通过后台轻线程轮询 `GetAsyncKeyState`，即使游戏前台获焦也能立即响应。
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

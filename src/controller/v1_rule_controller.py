"""V1 固定判定窗 4 分类规则控制器（实现 BaseController 接口）。

核心状态逻辑：
1. 置信度门槛：非 empty 类别若置信度低于 `confidence_threshold`，视为 empty，防止误触。
2. 连续帧确认：可选要求连续 N 帧看到同一类别才确认（默认 1 帧追求最低延迟，可调为 2 帧抗闪烁）。
3. 长按维持（hold）：进入 hold 状态发送 `press` 并保持，仅在连续丢失 `hold_release_grace_frames` 帧后发送 `release`。
4. 普通击打（hit）：受同轨冷却时间 `hit_cooldown_ms` 防抖限制，避免一个音符在窗内停留 3-5 帧被连打多次。
5. 齿轮躲避（gear）：若某轨出现齿轮且另一轨安全，自动向另一轨发送一次短按切轨躲避（受 `gear_avoid_cooldown_ms` 限制）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from src.interfaces import (
    BaseController,
    KeyAction,
    KeyActions,
    LanePrediction,
    PerceptionResult,
)

LaneName = Literal["upper", "lower"]


@dataclass
class _LaneState:
    is_holding: bool = False
    hold_miss_frames: int = 0
    last_hit_ms: float = -1e9
    last_gear_dodge_ms: float = -1e9
    pending_class: str = "empty"
    pending_count: int = 0


class V1RuleController(BaseController):
    """Muse Dash V1 双轨规则控制器。"""

    def __init__(
        self,
        upper_key: str = "f",
        lower_key: str = "j",
        tap_duration_ms: float = 28.0,
        confidence_threshold: float = 0.65,
        hit_cooldown_ms: float = 110.0,
        gear_avoid_cooldown_ms: float = 180.0,
        hold_release_grace_frames: int = 2,
        consecutive_confirm_frames: int = 1,
        dodge_gear_by_opposite_lane: bool = True,
    ) -> None:
        self.keys: dict[LaneName, str] = {"upper": upper_key, "lower": lower_key}
        self.tap_duration_ms = float(tap_duration_ms)
        self.confidence_threshold = float(confidence_threshold)
        self.hit_cooldown_ms = float(hit_cooldown_ms)
        self.gear_avoid_cooldown_ms = float(gear_avoid_cooldown_ms)
        self.hold_release_grace_frames = max(1, int(hold_release_grace_frames))
        self.consecutive_confirm_frames = max(1, int(consecutive_confirm_frames))
        self.dodge_gear_by_opposite_lane = bool(dodge_gear_by_opposite_lane)

        self._states: dict[LaneName, _LaneState] = {
            "upper": _LaneState(),
            "lower": _LaneState(),
        }

    @classmethod
    def from_capture_config(cls, cfg: dict[str, Any]) -> V1RuleController:
        inp = cfg["input"]
        ctrl = cfg["controller"]
        return cls(
            upper_key=inp["upper_key"],
            lower_key=inp["lower_key"],
            tap_duration_ms=inp.get("tap_duration_ms", 28.0),
            confidence_threshold=ctrl.get("confidence_threshold", 0.65),
            hit_cooldown_ms=ctrl.get("hit_cooldown_ms", 110.0),
            gear_avoid_cooldown_ms=ctrl.get("gear_avoid_cooldown_ms", 180.0),
            hold_release_grace_frames=ctrl.get("hold_release_grace_frames", 2),
            consecutive_confirm_frames=ctrl.get("consecutive_confirm_frames", 1),
            dodge_gear_by_opposite_lane=ctrl.get("dodge_gear_by_opposite_lane", True),
        )

    def _effective_class(self, lane: LaneName, pred: LanePrediction) -> str:
        raw_cls = pred.class_name
        if raw_cls != "empty" and pred.confidence < self.confidence_threshold:
            raw_cls = "empty"

        st = self._states[lane]
        if raw_cls == st.pending_class:
            st.pending_count += 1
        else:
            st.pending_class = raw_cls
            st.pending_count = 1

        if raw_cls == "empty":
            return "empty"
        if st.pending_count >= self.consecutive_confirm_frames:
            return raw_cls
        return "empty"

    def decide(
        self,
        perception_result: PerceptionResult,
        timestamp_ms: float,
    ) -> KeyActions:
        actions: list[KeyAction] = []

        upper_cls = self._effective_class("upper", perception_result.upper)
        lower_cls = self._effective_class("lower", perception_result.lower)
        lane_classes: dict[LaneName, str] = {"upper": upper_cls, "lower": lower_cls}

        # 第一遍：处理本轨的 hold（长按按下/维持/宽容松手）与 hit（防抖短按）
        for lane in ("upper", "lower"):
            lane_name: LaneName = lane
            cls_name = lane_classes[lane_name]
            st = self._states[lane_name]
            key = self.keys[lane_name]

            if cls_name == "hold":
                st.hold_miss_frames = 0
                if not st.is_holding:
                    st.is_holding = True
                    actions.append(
                        KeyAction(
                            lane=lane_name,
                            key=key,
                            action="press",
                            reason=f"{lane_name}:hold_start",
                        )
                    )
                continue

            # 当前帧不是 hold：若处于长按状态则累计宽容帧，超限时释放
            if st.is_holding:
                st.hold_miss_frames += 1
                if st.hold_miss_frames >= self.hold_release_grace_frames:
                    st.is_holding = False
                    st.hold_miss_frames = 0
                    actions.append(
                        KeyAction(
                            lane=lane_name,
                            key=key,
                            action="release",
                            reason=f"{lane_name}:hold_end",
                        )
                    )

            if cls_name == "hit":
                if (timestamp_ms - st.last_hit_ms) >= self.hit_cooldown_ms:
                    st.last_hit_ms = timestamp_ms
                    actions.append(
                        KeyAction(
                            lane=lane_name,
                            key=key,
                            action="tap",
                            duration_ms=self.tap_duration_ms,
                            reason=f"{lane_name}:hit",
                        )
                    )

        # 第二遍：处理 gear（齿轮躲避：向安全对侧轨道切轨）
        if self.dodge_gear_by_opposite_lane:
            for lane, opposite in (("upper", "lower"), ("lower", "upper")):
                src_lane: LaneName = lane
                dst_lane: LaneName = opposite
                if lane_classes[src_lane] != "gear":
                    continue
                # 若对侧也是齿轮，或者对侧已在长按/击打，不额外干扰
                if lane_classes[dst_lane] in ("gear", "hit", "hold"):
                    continue
                dst_state = self._states[dst_lane]
                if dst_state.is_holding:
                    continue
                src_state = self._states[src_lane]
                if (timestamp_ms - src_state.last_gear_dodge_ms) >= self.gear_avoid_cooldown_ms:
                    src_state.last_gear_dodge_ms = timestamp_ms
                    actions.append(
                        KeyAction(
                            lane=dst_lane,
                            key=self.keys[dst_lane],
                            action="tap",
                            duration_ms=self.tap_duration_ms,
                            reason=f"dodge_{src_lane}_gear",
                        )
                    )

        return KeyActions(actions=actions)

    def reset(self) -> KeyActions:
        """清空状态，若存在未松开的长按键则返回对应的 release 动作。"""
        release_actions: list[KeyAction] = []
        for lane in ("upper", "lower"):
            lane_name: LaneName = lane
            st = self._states[lane_name]
            if st.is_holding:
                release_actions.append(
                    KeyAction(
                        lane=lane_name,
                        key=self.keys[lane_name],
                        action="release",
                        reason="controller_reset",
                    )
                )
            self._states[lane_name] = _LaneState()
        return KeyActions(actions=release_actions)

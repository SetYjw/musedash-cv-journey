"""V1 固定判定窗 4 分类规则控制器（实现 BaseController 接口）。

核心状态逻辑（为什么这样设计）：
1. 置信度门槛：非 empty 类别若置信度低于 `confidence_threshold`，降级为 empty，过滤模糊边缘噪声。
2. 起按确认 vs 长按维持分离（关键避坑）：
   - 起按阶段：要求连续 `consecutive_confirm_frames` 帧看到同一类别才确认触发；
   - 长按维持阶段：一旦进入 `is_holding=True`，只要原始预测仍是 `hold`（且置信度 >= 维持门槛）就立刻清零丢失计数，
     不需要重新走 `consecutive_confirm_frames`，防止偶发单帧低置信度导致提前松手；
   - 在长按维持与松手宽容期（grace frames）内，严禁对同一条轨道再发 `tap`，避免与长按冲突。
3. 普通击打（hit）：受同轨冷却时间 `hit_cooldown_ms` 限制，防止同一音符在窗内停留 3–5 帧被连打多次。
4. 齿轮躲避（gear）：使用单次事件锁存 + 冷却，且仅在对侧原始预测确认安全（为 empty 且未长按）时触发切轨。
   （提示：V1 仅看两个固定判定窗，尚无角色当前所在轨道的显式观测；如需实机调试，可在 v0_capture.yaml 开关此项。）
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
    gear_latched: bool = False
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
        self.hold_keep_threshold = min(self.confidence_threshold, 0.50)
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

    def _confirmed_class(self, lane: LaneName, pred: LanePrediction) -> str:
        """起按确认：应用置信度门槛与连续帧确认，返回本帧生效类别。"""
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
        raw_preds: dict[LaneName, LanePrediction] = {
            "upper": perception_result.upper,
            "lower": perception_result.lower,
        }
        lane_classes: dict[LaneName, str] = {
            "upper": self._confirmed_class("upper", perception_result.upper),
            "lower": self._confirmed_class("lower", perception_result.lower),
        }
        acted_lanes: set[LaneName] = set()

        # 第一遍：处理本轨的 hold（维持/宽容释放/起按）与 hit（防抖短按）
        for lane in ("upper", "lower"):
            lane_name: LaneName = lane
            cls_name = lane_classes[lane_name]
            raw_pred = raw_preds[lane_name]
            st = self._states[lane_name]
            key = self.keys[lane_name]

            # 情况 A：当前轨道已处于长按中 -> 走独立的“维持/宽容”逻辑，绝不发同轨 tap
            if st.is_holding:
                is_still_hold = (
                    raw_pred.class_name == "hold" and raw_pred.confidence >= self.hold_keep_threshold
                )
                if is_still_hold:
                    st.hold_miss_frames = 0
                else:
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
                        acted_lanes.add(lane_name)
                continue

            # 情况 B：尚未长按，但连续确认检测到 hold -> 按下并进入长按状态
            if cls_name == "hold":
                st.is_holding = True
                st.hold_miss_frames = 0
                actions.append(
                    KeyAction(
                        lane=lane_name,
                        key=key,
                        action="press",
                        reason=f"{lane_name}:hold_start",
                    )
                )
                acted_lanes.add(lane_name)
                continue

            # 情况 C：确认检测到普通 hit -> 冷却通过则短按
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
                    acted_lanes.add(lane_name)

        # 第二遍：处理 gear（齿轮躲避：单次事件锁存 + 确认对侧原始预测安全后切轨）
        for lane in ("upper", "lower"):
            lane_name = lane
            if raw_preds[lane_name].class_name != "gear":
                self._states[lane_name].gear_latched = False

        if self.dodge_gear_by_opposite_lane:
            for lane, opposite in (("upper", "lower"), ("lower", "upper")):
                src_lane: LaneName = lane
                dst_lane: LaneName = opposite
                if lane_classes[src_lane] != "gear":
                    continue
                src_state = self._states[src_lane]
                dst_state = self._states[dst_lane]
                # 对侧只要原始预测不是明确 empty、或对侧本帧已有动作/正在长按，就不额外插入躲避动作
                if raw_preds[dst_lane].class_name != "empty":
                    continue
                if dst_state.is_holding or dst_lane in acted_lanes:
                    continue
                if src_state.gear_latched:
                    continue
                if (timestamp_ms - src_state.last_gear_dodge_ms) >= self.gear_avoid_cooldown_ms:
                    src_state.last_gear_dodge_ms = timestamp_ms
                    src_state.gear_latched = True
                    actions.append(
                        KeyAction(
                            lane=dst_lane,
                            key=self.keys[dst_lane],
                            action="tap",
                            duration_ms=self.tap_duration_ms,
                            reason=f"dodge_{src_lane}_gear",
                        )
                    )
                    acted_lanes.add(dst_lane)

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

"""YAML 配置读取、校验与保存工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.interfaces import CLASS_NAMES, ROIBox


def load_yaml(path: str | Path) -> dict[str, Any]:
    """加载 YAML 文件为字典。"""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path.resolve()}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是键值映射: {cfg_path}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """将配置字典以易读格式写回 YAML 文件。"""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def load_capture_config(path: str | Path) -> dict[str, Any]:
    """加载并校验 v0_capture.yaml。"""
    cfg = load_yaml(path)
    required_sections = ("window", "roi", "input", "controller")
    for sec in required_sections:
        if sec not in cfg or not isinstance(cfg[sec], dict):
            raise ValueError(f"v0_capture 配置缺少必要段落: '{sec}'")

    for lane in ("upper", "lower"):
        if lane not in cfg["roi"]:
            raise ValueError(f"roi 配置缺少 '{lane}' 判定窗定义")
        box = ROIBox.from_dict(cfg["roi"][lane])
        if box.width <= 0 or box.height <= 0:
            raise ValueError(f"roi.{lane} 宽高必须为正整数，当前: {box}")

    if int(cfg["window"].get("expected_width", 0)) <= 0 or int(cfg["window"].get("expected_height", 0)) <= 0:
        raise ValueError("window.expected_width / expected_height 必须为正整数")

    return cfg


def load_train_config(path: str | Path) -> dict[str, Any]:
    """加载并校验 v1_train.yaml。"""
    cfg = load_yaml(path)
    required_sections = ("data", "augmentations", "model", "train", "checkpoint", "logging")
    for sec in required_sections:
        if sec not in cfg or not isinstance(cfg[sec], dict):
            raise ValueError(f"v1_train 配置缺少必要段落: '{sec}'")

    class_names = tuple(cfg["data"].get("class_names", []))
    if class_names != CLASS_NAMES:
        raise ValueError(
            f"data.class_names 必须严格等于 {list(CLASS_NAMES)}，当前为 {list(class_names)}"
        )

    if int(cfg["data"].get("image_size", 0)) <= 0:
        raise ValueError("data.image_size 必须为正整数")
    if int(cfg["train"].get("epochs", 0)) <= 0:
        raise ValueError("train.epochs 必须为正整数")
    if float(cfg["train"].get("lr", 0)) <= 0:
        raise ValueError("train.lr 必须大于 0")

    return cfg

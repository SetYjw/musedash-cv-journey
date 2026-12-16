"""Muse Dash CV Journey (V1) 冒烟测试套件。

验证内容：
1. YAML 配置解析与校验（v0_capture.yaml, v1_train.yaml）
2. 三层抽象接口契约、ROI 裁剪、V1 规则控制器（击打防抖、长按维持与宽容释放、齿轮切轨、Reset 保护）与 Dry-run 按键驱动
3. 离线日志降级与 JSONL 写入
4. 数据集分层划分与 dataset.zip 打包逻辑
5. 教学脚手架（src/）的 `# TODO(Learner)` 完整性与 `NotImplementedError` 行为
6. 全部 Jupyter Notebook JSON 格式校验与 5 份中文文档链接完整性校验
7. （安装 PyTorch 后自动运行）`solutions/` 数据集、增强、轻量 CNN 前向、单 Epoch 训练/验证、Checkpoint 续训、混淆矩阵绘图与虚拟 Dry-run 端到端推理

运行方式：
    pytest tests/test_smoke.py -v
    # 若本地尚未安装 pytest，也可直接运行内置自检入口：
    python tests/test_smoke.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HAS_PYTEST = importlib.util.find_spec("pytest") is not None
HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchvision") is not None
)

if HAS_PYTEST:
    import pytest

from src.controller.v1_rule_controller import V1RuleController
from src.interfaces import (
    CLASS_NAMES,
    LanePrediction,
    PerceptionResult,
    ROIBox,
)
from src.io.input_driver import InputDriver
from src.io.screen_capture import MockCaptureProvider
from src.utils.config import load_capture_config, load_train_config
from src.utils.logger import ExperimentLogger


def _load_module_from_path(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_pred(cls_name: str, conf: float = 0.95) -> LanePrediction:
    idx = CLASS_NAMES.index(cls_name)
    probs = [0.0] * len(CLASS_NAMES)
    probs[idx] = conf
    rem = (1.0 - conf) / (len(CLASS_NAMES) - 1)
    for i in range(len(CLASS_NAMES)):
        if i != idx:
            probs[i] = rem
    return LanePrediction(
        class_id=idx,
        class_name=cls_name,
        confidence=conf,
        probabilities=tuple(probs),
    )


def _create_synthetic_labeled_dir(root: Path, counts: dict[str, int]) -> None:
    rng = np.random.default_rng(123)
    for cls_name, n in counts.items():
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"{cls_name}_{i:03d}.png")


def test_configs_parse_and_validate() -> None:
    cap_cfg = load_capture_config(PROJECT_ROOT / "configs" / "v0_capture.yaml")
    train_cfg = load_train_config(PROJECT_ROOT / "configs" / "v1_train.yaml")

    assert cap_cfg["window"]["expected_width"] == 1280
    assert cap_cfg["window"]["expected_height"] == 720
    assert cap_cfg["input"]["emergency_stop_key"].lower() in ("f12", "esc")

    assert tuple(train_cfg["data"]["class_names"]) == CLASS_NAMES
    assert train_cfg["data"]["image_size"] == 64
    assert train_cfg["model"]["arch"] == "simple_cnn"


def test_interfaces_roi_controller_and_dry_run_driver() -> None:
    # 1. MockCaptureProvider 与 ROIBox 安全裁剪
    cap = MockCaptureProvider(width=1280, height=720)
    frame, ts = cap.grab()
    assert frame.shape == (720, 1280, 3) and ts > 0

    roi = ROIBox(x=320, y=200, width=96, height=96)
    crop = roi.crop(frame)
    assert crop.shape == (96, 96, 3)

    # 越界 ROI 应自动钳位而不崩溃
    edge_roi = ROIBox(x=1250, y=700, width=96, height=96)
    edge_crop = edge_roi.crop(frame)
    assert edge_crop.shape[0] > 0 and edge_crop.shape[1] > 0

    # 2. V1RuleController 行为验证
    ctrl = V1RuleController(
        upper_key="f",
        lower_key="j",
        confidence_threshold=0.65,
        hit_cooldown_ms=100.0,
        gear_avoid_cooldown_ms=150.0,
        hold_release_grace_frames=2,
        consecutive_confirm_frames=1,
    )

    # 低置信度过滤：不应触发动作
    low_conf = PerceptionResult(upper=_make_pred("hit", 0.4), lower=_make_pred("empty", 0.9))
    assert ctrl.decide(low_conf, 1000.0).is_empty()

    # 普通 hit 触发 + 冷却防抖
    hit_res = PerceptionResult(upper=_make_pred("hit", 0.92), lower=_make_pred("empty", 0.95))
    act1 = ctrl.decide(hit_res, 1100.0)
    assert len(act1.actions) == 1 and act1.actions[0].action == "tap" and act1.actions[0].key == "f"
    # 30ms 后仍在冷却期内，不应连打
    assert ctrl.decide(hit_res, 1130.0).is_empty()
    # 120ms 后冷却结束，再次触发
    act2 = ctrl.decide(hit_res, 1220.0)
    assert len(act2.actions) == 1 and act2.actions[0].action == "tap"

    # 长按 hold 维持 + 宽容 2 帧再释放
    hold_res = PerceptionResult(upper=_make_pred("empty", 0.95), lower=_make_pred("hold", 0.9))
    empty_res = PerceptionResult(upper=_make_pred("empty", 0.95), lower=_make_pred("empty", 0.95))
    act_hold = ctrl.decide(hold_res, 1300.0)
    assert len(act_hold.actions) == 1 and act_hold.actions[0].action == "press" and act_hold.actions[0].key == "j"
    # 持续 hold 不重复发 press
    assert ctrl.decide(hold_res, 1320.0).is_empty()
    # 偶发 1 帧空窗在宽容期内不松手
    assert ctrl.decide(empty_res, 1340.0).is_empty()
    # 连续第 2 帧空窗触发 release
    act_rel = ctrl.decide(empty_res, 1360.0)
    assert len(act_rel.actions) == 1 and act_rel.actions[0].action == "release" and act_rel.actions[0].key == "j"

    # 齿轮躲避：上轨齿轮触发下轨 'j' 切轨
    gear_res = PerceptionResult(upper=_make_pred("gear", 0.9), lower=_make_pred("empty", 0.9))
    act_dodge = ctrl.decide(gear_res, 1500.0)
    assert len(act_dodge.actions) == 1 and act_dodge.actions[0].key == "j" and act_dodge.actions[0].action == "tap"

    # 3. InputDriver dry-run、代次防竞态与急停闩锁
    import time

    ctrl.decide(hold_res, 1600.0)
    with InputDriver(dry_run=True) as driver:
        # 3a. tap -> press：旧 tap 定时器到点绝不能误放后来接管的 hold 长按
        driver.tap("f", duration_ms=25.0)
        driver.press("f")
        time.sleep(0.05)
        assert "f" in driver.pressed_keys, "旧 tap 定时器误释放了后续 press 长按！"
        driver.release("f")
        assert "f" not in driver.pressed_keys

        # 3b. reset 释放挂起长按
        driver.press("j")
        assert "j" in driver.pressed_keys
        rel_on_reset = ctrl.reset()
        assert any(a.action == "release" and a.key == "j" for a in rel_on_reset.actions)
        driver.execute(rel_on_reset)
        assert "j" not in driver.pressed_keys

        # 3c. emergency_stop 原子急停闩锁：触发后立刻松键且禁止再发出任何按键
        driver.press("f")
        driver.emergency_stop()
        assert driver.stopped and not driver.pressed_keys
        driver.press("f")
        driver.tap("j", duration_ms=10.0)
        assert not driver.pressed_keys, "急停触发后仍发出了新按键！"

    # 4. V1RuleController 进阶安全边界：consecutive_confirm_frames=2 时长按维持不误松、宽容期不误发同轨 tap
    ctrl2 = V1RuleController(
        upper_key="f",
        lower_key="j",
        confidence_threshold=0.65,
        consecutive_confirm_frames=2,
        hold_release_grace_frames=2,
    )
    h_pred = PerceptionResult(upper=_make_pred("hold", 0.9), lower=_make_pred("empty", 0.9))
    low_pred = PerceptionResult(upper=_make_pred("hold", 0.4), lower=_make_pred("empty", 0.9))
    hit_same = PerceptionResult(upper=_make_pred("hit", 0.95), lower=_make_pred("empty", 0.9))
    assert ctrl2.decide(h_pred, 100.0).is_empty()  # 第 1 帧待确认
    start_act = ctrl2.decide(h_pred, 120.0)        # 第 2 帧确认起按
    assert len(start_act.actions) == 1 and start_act.actions[0].action == "press"
    # 偶发 1 帧低置信度 + 紧接 1 帧高置信度 hold -> 必须保持长按，绝不松手！
    assert ctrl2.decide(low_pred, 140.0).is_empty()
    assert ctrl2.decide(h_pred, 160.0).is_empty()
    # 长按期间哪怕出现单帧 hit 误判，宽容期内也绝不发同轨 tap
    assert ctrl2.decide(hit_same, 180.0).is_empty()


def test_experiment_logger_offline_fallback() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        logger = ExperimentLogger(backend="wandb", output_dir=tmp, run_name="smoke")
        # 无 API Key 时应优雅降级而不是抛错
        logger.log_metrics({"train_loss": 0.5, "val_macro_f1": 0.8}, step=1)
        logger.finish()

        metrics_path = Path(tmp) / "metrics.jsonl"
        assert metrics_path.exists()
        lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["train_loss"] == 0.5 and rec["step"] == 1


def test_pack_dataset_and_zip_layout() -> None:
    pack_mod = _load_module_from_path(
        "pack_dataset_mod", PROJECT_ROOT / "scripts" / "05_pack_dataset.py"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        labeled = tmp_path / "labeled"
        dataset_dir = tmp_path / "dataset"
        zip_path = tmp_path / "dataset.zip"

        _create_synthetic_labeled_dir(
            labeled, {"empty": 20, "hit": 10, "gear": 5, "hold": 5}
        )
        stats = pack_mod.pack_dataset(
            input_dir=labeled,
            output_dir=dataset_dir,
            zip_path=zip_path,
            val_ratio=0.2,
            seed=42,
        )
        assert stats["total"] == 40
        assert stats["total_train"] == 32 and stats["total_val"] == 8
        assert zip_path.exists()

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            assert len(names) == 40
            assert any(n.startswith("train/empty/") for n in names)
            assert any(n.startswith("val/gear/") for n in names)

        # 安全保护：output_dir 与 input_dir 重叠时必须拒绝且不删除源标注
        try:
            pack_mod.pack_dataset(input_dir=labeled, output_dir=labeled, zip_path=zip_path)
            raise AssertionError("应拒绝 input_dir == output_dir")
        except ValueError:
            assert (labeled / "empty").exists()


def test_scaffolds_have_todos_and_matching_solutions() -> None:
    pairs = [
        ("src/data/dataset.py", "solutions/data/dataset.py"),
        ("src/data/transforms.py", "solutions/data/transforms.py"),
        ("src/models/simple_cnn.py", "solutions/models/simple_cnn.py"),
        ("src/engine/trainer.py", "solutions/engine/trainer.py"),
    ]
    for scaffold_rel, sol_rel in pairs:
        scaffold_file = PROJECT_ROOT / scaffold_rel
        sol_file = PROJECT_ROOT / sol_rel
        assert scaffold_file.exists(), f"缺少脚手架文件: {scaffold_rel}"
        assert sol_file.exists(), f"缺少对应参考实现: {sol_rel}"
        scaffold_text = scaffold_file.read_text(encoding="utf-8")
        sol_text = sol_file.read_text(encoding="utf-8")
        assert "# TODO(Learner)" in scaffold_text, f"{scaffold_rel} 缺少 # TODO(Learner) 标记"
        assert "NotImplementedError" not in sol_text, f"{sol_rel} 不应包含未实现占位符"


def test_notebooks_valid_json_and_structure() -> None:
    lab_files = [
        PROJECT_ROOT / "labs" / "01_tensor_and_autograd.ipynb",
        PROJECT_ROOT / "labs" / "02_mlp_mnist_pipeline.ipynb",
        PROJECT_ROOT / "labs" / "03_cnn_cifar10_visual.ipynb",
    ]
    sol_lab_files = [
        PROJECT_ROOT / "solutions" / "labs" / "01_tensor_and_autograd_solution.ipynb",
        PROJECT_ROOT / "solutions" / "labs" / "02_mlp_mnist_pipeline_solution.ipynb",
        PROJECT_ROOT / "solutions" / "labs" / "03_cnn_cifar10_visual_solution.ipynb",
    ]
    colab_nb = PROJECT_ROOT / "notebooks" / "colab_train_runner.ipynb"

    for nb_path in (*lab_files, *sol_lab_files, colab_nb):
        assert nb_path.exists(), f"缺少 Notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "cells" in data and len(data["cells"]) >= 5

    for nb_path in lab_files:
        text = nb_path.read_text(encoding="utf-8")
        assert "本节核心目标" in text and "TODO(Learner)" in text and "assert " in text

    colab_text = colab_nb.read_text(encoding="utf-8")
    for kw in ("nvidia-smi", "drive.mount", "userdata", "git pull", "/content/data", "--resume", "best.pth"):
        assert kw in colab_text, f"Colab 启动器缺少关键步骤关键字: {kw}"


def test_docs_exist_and_no_broken_relative_links() -> None:
    expected_docs = [
        "00_START_HERE.md",
        "01_LEARNING_ROADMAP.md",
        "02_COLAB_REMOTE_WORKFLOW.md",
        "03_V0_DATA_COLLECTION_GUIDE.md",
        "04_DEBUG_AND_ITERATION.md",
        "05_PYTORCH_CONCEPT_MAP.md",
    ]
    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

    for doc_name in expected_docs:
        doc_path = PROJECT_ROOT / "docs" / doc_name
        assert doc_path.exists(), f"缺少引导文档: {doc_path}"
        content = doc_path.read_text(encoding="utf-8")
        assert len(content) > 800, f"文档内容过短: {doc_name}"

        for raw_link in link_pattern.findall(content):
            if raw_link.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = (doc_path.parent / raw_link.split("#")[0]).resolve()
            assert target.exists(), f"文档 {doc_name} 存在断链: {raw_link} -> {target}"


def test_solution_pytorch_pipeline_end_to_end() -> None:
    if not HAS_TORCH:
        if HAS_PYTEST:
            pytest.skip("当前环境尚未安装 PyTorch，安装后运行 pytest 将自动执行完整深度学习冒烟测试。")
        print("[SKIP] 未检测到 PyTorch，跳过深度学习冒烟测试。")
        return

    import torch
    from torch.utils.data import DataLoader

    from scripts.run_ai import run_ai_loop
    from scripts.train import run_training
    from solutions.data.dataset import MuseDashWindowDataset, compute_class_weights
    from solutions.data.transforms import build_eval_transform, build_train_transform
    from solutions.models.simple_cnn import SimpleMuseDashCNN
    from src.engine.evaluator import benchmark_inference_latency

    # 1. 模型前向维度检查（64x64 与 96x96）
    model = SimpleMuseDashCNN(num_classes=4, base_channels=16, dropout=0.1)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 4)
    assert model(torch.randn(2, 3, 96, 96)).shape == (2, 4)

    # 2. 基准延迟测速函数检查
    bench = benchmark_inference_latency(model, image_size=64, batch_size=2, device="cpu", warmup_iters=2, measure_iters=5)
    assert bench["mean_ms"] > 0 and bench["fps_equivalent"] > 0

    # 3. 合成数据集 -> 训练 1 Epoch -> 断点恢复续训第 2 Epoch -> 虚拟 Dry-run 推理
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        out_dir = tmp_path / "ckpt"

        _create_synthetic_labeled_dir(train_dir, {"empty": 8, "hit": 4, "gear": 4, "hold": 4})
        _create_synthetic_labeled_dir(val_dir, {"empty": 4, "hit": 2, "gear": 2, "hold": 2})

        ds = MuseDashWindowDataset(train_dir, transform=build_train_transform(64))
        assert len(ds) == 20
        weights = compute_class_weights(ds.class_counts, power=0.5)
        assert weights.shape == (4,) and weights[1] > weights[0]
        _ = next(iter(DataLoader(ds, batch_size=4)))

        train_cfg = load_train_config(PROJECT_ROOT / "configs" / "v1_train.yaml")
        train_cfg["data"]["train_dir"] = str(train_dir)
        train_cfg["data"]["val_dir"] = str(val_dir)
        train_cfg["data"]["batch_size"] = 8
        train_cfg["data"]["num_workers"] = 0
        train_cfg["model"]["base_channels"] = 16
        train_cfg["train"]["epochs"] = 1
        train_cfg["train"]["use_amp"] = False
        train_cfg["checkpoint"]["output_dir"] = str(out_dir)

        res1 = run_training(train_cfg, use_solution=True, resume=False, device_override="cpu")
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["last_checkpoint"]).exists()
        assert Path(res1["confusion_matrix_path"]).exists()

        # 测试断点续训到第 2 轮
        train_cfg["train"]["epochs"] = 2
        res2 = run_training(train_cfg, use_solution=True, resume=True, device_override="cpu")
        assert len(res2["history"]) == 1 and res2["history"][0]["epoch"] == 2

        # 测试虚拟 Dry-run 推理主循环（无 GUI、无真实按键）
        cap_cfg = load_capture_config(PROJECT_ROOT / "configs" / "v0_capture.yaml")
        cap_cfg["window"]["target_fps"] = 200
        ai_stats = run_ai_loop(
            capture_cfg=cap_cfg,
            train_cfg=train_cfg,
            checkpoint_path=res2["best_checkpoint"],
            dry_run=True,
            use_mock_capture=True,
            use_solution=True,
            max_frames=5,
            show_gui=False,
            device_override="cpu",
        )
        assert ai_stats["frames_processed"] == 5

        # 确认验证期预处理严格确定性
        eval_tf = build_eval_transform(64)
        sample = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        assert torch.allclose(eval_tf(sample), eval_tf(sample))


if __name__ == "__main__":
    test_fns = [
        test_configs_parse_and_validate,
        test_interfaces_roi_controller_and_dry_run_driver,
        test_experiment_logger_offline_fallback,
        test_pack_dataset_and_zip_layout,
        test_scaffolds_have_todos_and_matching_solutions,
        test_notebooks_valid_json_and_structure,
        test_docs_exist_and_no_broken_relative_links,
        test_solution_pytorch_pipeline_end_to_end,
    ]
    for fn in test_fns:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nSmoke test run completed.")

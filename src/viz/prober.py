"""在 CPU 上运行小样本，使用 PIL 生成 PNG。

Notebook 探测使用指定任务的保存代码。源码探测按请求读取受信任的本地
项目文件。300 ms 是热路径目标，首次初始化与实际耗时取决于运行环境。
"""

from __future__ import annotations

import ast
import base64
import gzip
import importlib.util
import io
import json
import struct
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .catalog import LAB01, LAB02, LAB03
from .scanner import _assignments, _definition, _filled, _read_notebook, _training_loop

_CLASSES = ("empty", "hit", "gear", "hold")
_FASHION = (
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Boot",
)
_CPU = torch.device("cpu")
_PROBE_LOCK = Lock()


@contextmanager
def _fresh_module(root: Path, module_name: str):
    package, _, basename = module_name.rpartition(".")
    alias = f"{package}._viz_probe_{basename}"
    path = root.joinpath(*module_name.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None:
        raise ImportError(f"无法载入 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        yield module
    finally:
        sys.modules.pop(alias, None)


class _Probe:
    def __init__(self, root: Path, mode: str, result: dict[str, Any], stack: ExitStack) -> None:
        self.root = root
        self.solution = mode == "solution"
        self.result = result
        self.stack = stack

    def module(self, relative_name: str, *, shared: bool = False):
        prefix = "solutions" if self.solution and not shared else "src"
        return self.stack.enter_context(_fresh_module(self.root, f"{prefix}.{relative_name}"))

    def notebook(self, file: str) -> list[ast.Module]:
        trees, errors = _read_notebook(self.root / file)
        if errors:
            self.result["details"]["notebook_parse_notes"] = errors
        return trees

    def tensor(self, name: str, tensor: torch.Tensor) -> None:
        value = tensor.detach().cpu()
        samples = value.float()
        self.result["tensors"].append({
            "name": name,
            "shape": str(tuple(value.shape)),
            "dtype": str(value.dtype).removeprefix("torch."),
            "min": float(samples.min()),
            "max": float(samples.max()),
            "mean": float(samples.mean()),
        })

    def image(self, label: str, image: Image.Image) -> None:
        output = io.BytesIO()
        image.save(output, format="PNG", compress_level=1)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        self.result["images"].append({"label": label, "data_url": f"data:image/png;base64,{encoded}"})

    def bars(self, labels, values, *, probabilities: bool = False) -> None:
        for label, item in zip(labels, values, strict=True):
            value = float(item)
            display = f"{value:.1%}" if probabilities else f"{value:.4g}"
            self.result["bars"].append({"label": label, "value": value, "display": display})

    def bar_image(self, label: str) -> None:
        bars = self.result["bars"]
        rows = Image.new("RGB", (380, 12 + 23 * len(bars)), "#101c2b")
        draw = ImageDraw.Draw(rows)
        limit = max((abs(bar["value"]) for bar in bars), default=0.0) or 1.0
        for index, bar in enumerate(bars):
            y = 7 + 23 * index
            draw.text((10, y), bar["label"], fill="#e8edf5")
            width = round(168 * abs(bar["value"]) / limit)
            if width:
                draw.rectangle((128, y + 1, 127 + width, y + 12), fill="#4db7d5")
            draw.text((309, y), bar["display"], fill="#e8edf5")
        self.image(label, rows)


def _namespace(**values: Any) -> dict[str, Any]:
    return {"torch": torch, "nn": nn, "device": _CPU, **values}


def _exec_nodes(nodes: list[ast.stmt], filename: str, namespace: dict[str, Any]) -> None:
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, filename, "exec"), namespace)


def _load_definition(probe: _Probe, file: str, name: str):
    target = _definition([tree.body for tree in probe.notebook(file)], name)
    if not isinstance(target, (ast.FunctionDef, ast.ClassDef)):
        raise NotImplementedError(f"{file} 中尚未找到可运行的 {name} 定义。")
    namespace = _namespace()
    _exec_nodes([target], file, namespace)
    return namespace[name]


def _glyph(kind: str) -> Image.Image:
    image = Image.new("RGB", (96, 96), "#182646")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((5, 10, 90, 85), radius=14, fill="#2c4070", outline="#899dc5", width=2)
    draw.ellipse((18, 28, 56, 66), outline="#9eb4d3", width=2)
    if kind == "hit":
        draw.ellipse((44, 24, 82, 62), fill="#ef718b", outline="#fff3b8", width=3)
        draw.ellipse((54, 34, 61, 41), fill="#ffffff")
    elif kind == "gear":
        draw.polygon(
            [(66, 17), (72, 33), (89, 32), (79, 46), (91, 60), (73, 60),
             (66, 77), (58, 61), (41, 61), (51, 46), (40, 33), (57, 33)],
            fill="#e8c45c",
        )
        draw.ellipse((58, 39, 74, 55), fill="#273850")
    elif kind == "hold":
        draw.rounded_rectangle((29, 34, 89, 63), radius=12, fill="#59d3be", outline="#c3fff2", width=2)
        draw.ellipse((33, 38, 54, 59), fill="#e5ffef")
    return image


def _pixels(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image, copy=True))


def _rgb(tensor: torch.Tensor) -> Image.Image:
    pixels = tensor.detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8)
    return Image.fromarray(pixels.permute(1, 2, 0).contiguous().numpy())


def _lab01_preprocess(probe: _Probe) -> None:
    sample = _glyph("hit")
    raw = torch.stack([_pixels(sample), _pixels(_glyph("hold"))])
    spot = torch.zeros((1, 2, 3, 3), dtype=torch.uint8)
    spot[0, 1, 2] = torch.tensor([51, 102, 255], dtype=torch.uint8)

    if probe.solution:
        def preprocess(value: torch.Tensor, device: torch.device) -> torch.Tensor:
            return value.permute(0, 3, 1, 2).float().div(255).to(device)
    else:
        preprocess = _load_definition(probe, LAB01, "preprocess_batch")

    output = preprocess(raw, _CPU)
    mapped = preprocess(spot, _CPU)
    probe.tensor("raw_nhwc", raw)
    probe.tensor("preprocessed_nchw", output)
    probe.image("转换前的 RGB 切片", sample)
    probe.image("由 NCHW 输出重建的切片", _rgb(output[0]))
    probe.result["details"].update({
        "pixel_nhwc": spot[0, 1, 2].tolist(),
        "pixel_nchw": mapped[0, :, 1, 2].tolist(),
        "pixel_matches": bool(torch.allclose(mapped[0, :, 1, 2].float(), spot[0, 1, 2].float() / 255)),
        "device": str(output.device),
    })


def _lab01_autograd(probe: _Probe) -> None:
    x = torch.linspace(-2, 2, 128).unsqueeze(1)
    y = 3.5 * x - 1.2
    w = torch.zeros((1, 1), requires_grad=True)
    b = torch.zeros((1,), requires_grad=True)
    lr = 0.05
    gradients = {}

    def record(name: str):
        def hook(gradient: torch.Tensor) -> None:
            gradients[name] = gradient.detach().clone()
        return hook

    with w.register_hook(record("w")), b.register_hook(record("b")):
        if probe.solution:
            prediction = x @ w + b
            loss = ((prediction - y) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                w.sub_(lr * w.grad)
                b.sub_(lr * b.grad)
                w.grad.zero_()
                b.grad.zero_()
        else:
            loop = _training_loop(probe.notebook(LAB01), "w")
            if loop is None:
                raise NotImplementedError("尚未找到 Lab 01 手写梯度下降循环。")
            one_step = ast.copy_location(ast.For(
                target=loop.target,
                iter=ast.Tuple(elts=[ast.Constant(value=0)], ctx=ast.Load()),
                body=loop.body,
                orelse=[],
            ), loop)
            namespace = _namespace(x_data=x, y_true=y, w=w, b=b, lr=lr)
            _exec_nodes([one_step], LAB01, namespace)
            prediction = namespace["y_pred"]
            loss = namespace["loss"]
            w, b = namespace["w"], namespace["b"]

    demo = torch.tensor([1.0], requires_grad=True)
    (3 * demo).backward()
    first = demo.grad.item()
    (3 * demo).backward()
    accumulated = demo.grad.item()

    for name, tensor in (
        ("prediction", prediction), ("loss", loss),
        ("w.grad_before_clear", gradients["w"]), ("b.grad_before_clear", gradients["b"]),
        ("w_after_step", w), ("b_after_step", b),
    ):
        probe.tensor(name, tensor)
    probe.bars(("first backward", "second backward"), (first, accumulated))
    probe.bar_image("同一参数连续反传两次")
    probe.result["details"].update({
        "gradient_first": first,
        "gradient_accumulated": accumulated,
        "learning_rate": lr,
    })


def _idx_file(directory: Path, name: str):
    raw = directory / name
    if raw.is_file():
        return raw.open("rb")
    return gzip.open(directory / f"{name}.gz", "rb")


def _fashion_samples(
    root: Path, *, train: bool, limit: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    prefix = "train" if train else "t10k"
    for data_root in (root / "labs" / "_lab_data", root / "_lab_data"):
        raw = data_root / "FashionMNIST" / "raw"
        try:
            with (
                _idx_file(raw, f"{prefix}-images-idx3-ubyte") as images,
                _idx_file(raw, f"{prefix}-labels-idx1-ubyte") as labels,
            ):
                magic, count, height, width = struct.unpack(">IIII", images.read(16))
                label_magic, label_count = struct.unpack(">II", labels.read(8))
                if (magic, label_magic, height, width) != (2051, 2049, 28, 28):
                    continue
                if count != label_count or count < limit:
                    continue
                pixels = bytearray(images.read(limit * 28 * 28))
                classes = bytearray(labels.read(limit))
                if len(pixels) != limit * 28 * 28 or len(classes) != limit or max(classes) >= 10:
                    continue
                batch = torch.frombuffer(pixels, dtype=torch.uint8).reshape(limit, 1, 28, 28)
                targets = torch.frombuffer(classes, dtype=torch.uint8).long()
                return batch.float().div(127.5).sub(1), targets, "本地 Fashion-MNIST"
        except (OSError, EOFError, struct.error):
            continue

    glyphs = torch.stack([
        _pixels(_glyph(_CLASSES[index % 4]).convert("L").resize((28, 28))).roll(
            (index // 4, index % 5), dims=(0, 1)
        )
        for index in range(10)
    ])
    labels = (torch.arange(limit) + (0 if train else 3)) % 10
    return glyphs[labels].unsqueeze(1).float().div(127.5).sub(1), labels, "合成灰度图"


def _gray_preview(batch: torch.Tensor) -> Image.Image:
    count = min(8, len(batch))
    grid = Image.new("L", (count * 58, 58), 25)
    for index, tensor in enumerate(batch[:count]):
        pixels = tensor[0].detach().cpu().add(1).mul(127.5).clamp(0, 255).to(torch.uint8)
        tile = Image.fromarray(pixels.numpy()).resize((56, 56), Image.Resampling.NEAREST)
        grid.paste(tile, (index * 58 + 1, 1))
    return grid


def _single_process_loader(*args, **kwargs) -> DataLoader:
    kwargs["num_workers"] = 0
    kwargs["persistent_workers"] = False
    kwargs["pin_memory"] = False
    kwargs["timeout"] = 0
    kwargs["prefetch_factor"] = None
    return DataLoader(*args, **kwargs)


def _lab02_dataloader(probe: _Probe) -> None:
    x_train, y_train, train_source = _fashion_samples(probe.root, train=True)
    x_val, y_val, val_source = _fashion_samples(probe.root, train=False)
    train_ds = TensorDataset(x_train, y_train)
    val_ds = TensorDataset(x_val, y_val)

    if probe.solution:
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    else:
        assignments = dict(_assignments(probe.notebook(LAB02)))
        names = ("train_loader", "val_loader")
        for name in names:
            if name not in assignments or not _filled(assignments[name].value):
                raise NotImplementedError(f"请先在 Lab 02 创建 {name}。")
        selected = list(dict.fromkeys(assignments[name] for name in names))
        namespace = _namespace(DataLoader=_single_process_loader, train_ds=train_ds, val_ds=val_ds)
        _exec_nodes(selected, LAB02, namespace)
        train_loader, val_loader = (namespace[name] for name in names)

    images, labels = next(iter(train_loader))
    probe.tensor("images", images)
    probe.tensor("labels", labels)
    probe.image(f"训练批次前 8 张 · {train_source}", _gray_preview(images))
    train_sampler = type(train_loader.sampler).__name__
    val_sampler = type(val_loader.sampler).__name__
    probe.result["details"].update({
        "train_sampler": train_sampler,
        "val_sampler": val_sampler,
        "train_data": train_source,
        "val_data": val_source,
        "labels_preview": labels[:8].tolist(),
    })
    if val_sampler == "RandomSampler":
        probe.result["message"] = "批次已生成。提示：val_loader 当前为 shuffle=True，建议改为 False。"


def _lab02_mlp(probe: _Probe) -> None:
    images, labels, sample_source = _fashion_samples(probe.root, train=False, limit=1)
    if probe.solution:
        model = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 10),
        )
    else:
        model = _load_definition(probe, LAB02, "SimpleMLP")()
    model.eval()
    with torch.inference_mode():
        logits = model(images)
        probabilities = logits.softmax(dim=1)

    probe.tensor("input", images)
    probe.tensor("logits", logits)
    probe.tensor("softmax", probabilities)
    probe.bars(_FASHION, probabilities[0].tolist(), probabilities=True)
    probe.image(f"输入图像 · {sample_source}", _gray_preview(images))
    probe.bar_image("未训练 MLP 的类别概率")
    probe.result["details"].update({
        "sample_source": sample_source,
        "sample_label": int(labels[0]) if sample_source == "本地 Fashion-MNIST" else None,
        "predicted_class": _FASHION[int(probabilities.argmax(dim=1)[0])],
        "trained_weights": False,
    })


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class _ReferenceCIFARCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage1 = _conv_block(3, 32)
        self.stage2 = _conv_block(32, 64)
        self.stage3 = _conv_block(64, 128)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.stage3(self.stage2(self.stage1(x)))))


def _cifar_input() -> tuple[Image.Image, torch.Tensor]:
    image = _glyph("hit").resize((32, 32), Image.Resampling.BILINEAR)
    tensor = _pixels(image).permute(2, 0, 1).float().div(255)
    mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616)).view(3, 1, 1)
    return image, (tensor - mean) / std


def _cifar_model(probe: _Probe) -> nn.Module:
    if probe.solution:
        return _ReferenceCIFARCNN().eval()
    return _load_definition(probe, LAB03, "MiniCIFARCNN")(num_classes=10).eval()


def _heatmap(activation: torch.Tensor) -> Image.Image:
    value = activation.detach().cpu().float()
    minimum = value.min()
    gray = ((value - minimum) / (value.max() - minimum).clamp_min(1e-8) * 255).byte()
    colored = ImageOps.colorize(Image.fromarray(gray.numpy()), "#281956", "#ffe073")
    return colored.resize((96, 96), Image.Resampling.NEAREST)


def _lab03_cnn_stages(probe: _Probe) -> None:
    image, sample = _cifar_input()
    model = _cifar_model(probe)
    batch = sample.unsqueeze(0)
    with torch.inference_mode():
        stage1 = model.stage1(batch)
        stage2 = model.stage2(stage1)
        stage3 = model.stage3(stage2)
        pooled = model.pool(stage3)
        logits = model(batch)
    snapshots = (
        ("input", batch), ("stage1", stage1), ("stage2", stage2),
        ("stage3", stage3), ("pooled", pooled), ("logits", logits),
    )
    for name, tensor in snapshots:
        probe.tensor(name, tensor)
    probe.image("合成 RGB 输入", image.resize((96, 96)))
    for name, activation in snapshots[1:4]:
        probe.image(f"{name} · 通道 0", _heatmap(activation[0, 0]))
    probe.result["details"]["trained_weights"] = False


def _lab03_feature_maps(probe: _Probe) -> None:
    image, sample = _cifar_input()
    model = _cifar_model(probe)
    with torch.inference_mode():
        if probe.solution:
            fmap = model.stage1(sample.unsqueeze(0))[0].cpu()
        else:
            assignments = dict(_assignments(probe.notebook(LAB03)))
            assignment = assignments.get("fmap")
            if assignment is None or not _filled(assignment.value):
                raise NotImplementedError("请先在 Lab 03 为 fmap 填写 Stage 1 特征图提取代码。")
            namespace = _namespace(cnn=model, sample_img=sample, sample_label=0)
            _exec_nodes([assignment], LAB03, namespace)
            fmap = namespace["fmap"]
    probe.tensor("input", sample.unsqueeze(0))
    probe.tensor("fmap", fmap)
    probe.image("合成 RGB 输入", image.resize((96, 96)))
    for index, activation in enumerate(fmap[:4]):
        probe.image(f"Stage 1 · 通道 {index}", _heatmap(activation))
    probe.result["details"].update({"color_scale": "每个通道独立缩放", "trained_weights": False})


def _v1_dataset_weights(probe: _Probe) -> None:
    module = probe.module("data.dataset")
    with TemporaryDirectory(prefix="musedash-viz-") as directory:
        root = Path(directory)
        for name, count in zip(_CLASSES, (6, 2, 1, 1), strict=True):
            path = root / name
            path.mkdir()
            sample = _glyph(name)
            for index in range(count):
                sample.save(path / f"sample_{index}.png", compress_level=1)

        dataset = module.MuseDashWindowDataset(root, return_path=True)
        length = len(dataset)
        counts = [int(item) for item in dataset.class_counts]
        weights = module.compute_class_weights(counts, power=0.5)
        probe.tensor("class_counts", torch.tensor(counts, dtype=torch.int64))
        probe.tensor("class_weights", weights)
        probe.bars(_CLASSES, weights.detach().cpu().tolist())
        offset = 0
        for name, count in zip(_CLASSES, counts, strict=True):
            if count:
                image, label, path = dataset[offset]
                probe.image(f"{name} · label={label} · {Path(path).name}", image)
                offset += count

    probe.result["details"].update({
        "class_counts": dict(zip(_CLASSES, counts, strict=True)),
        "sample_count": length,
        "power": 0.5,
        "sample_source": "临时目录中的合成切片",
    })


def _v1_transforms(probe: _Probe) -> None:
    module = probe.module("data.transforms")
    aug = {
        "enable": True,
        "color_jitter": {"brightness": 0.35, "contrast": 0.35, "saturation": 0.45, "hue": 0.12},
        "random_affine": {
            "degrees": 0.0, "translate_x": 0.08, "translate_y": 0.08,
            "scale_min": 0.94, "scale_max": 1.06,
        },
        "random_erasing_p": 0.05,
    }
    train_tf = module.build_train_transform(image_size=64, aug_cfg=aug)
    eval_tf = module.build_eval_transform(image_size=64)
    image = _glyph("hit")
    train = train_tf(image)
    evaluation = eval_tf(image)
    mean = torch.tensor(module.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(module.IMAGENET_STD).view(3, 1, 1)
    probe.tensor("input_pil", _pixels(image))
    probe.tensor("train_tensor", train)
    probe.tensor("eval_tensor", evaluation)
    probe.image("原始 96×96 模拟切片", image)
    probe.image("训练增强后 · 反标准化显示", _rgb(train * std + mean))
    probe.image("验证预处理后 · 反标准化显示", _rgb(evaluation * std + mean))
    probe.result["details"].update({
        "eval_is_deterministic": bool(torch.equal(evaluation, eval_tf(image))),
        "train_ops": [type(op).__name__ for op in train_tf.transforms],
        "eval_ops": [type(op).__name__ for op in eval_tf.transforms],
    })


def _v1_cnn_forward(probe: _Probe) -> None:
    module = probe.module("models.simple_cnn")
    model = module.SimpleMuseDashCNN(num_classes=4, base_channels=32).eval()
    preview = _glyph("hit").resize((64, 64), Image.Resampling.BILINEAR)
    batch = _pixels(preview).permute(2, 0, 1).float().div(255).unsqueeze(0)
    activations = {}

    def record(name: str):
        def hook(_module, _args, value: torch.Tensor) -> None:
            activations[name] = value
        return hook

    with (
        model.features.register_forward_hook(record("features")),
        model.pool.register_forward_hook(record("pooled")),
        torch.inference_mode(),
    ):
        logits = model(batch)
        probabilities = logits.softmax(dim=-1)

    probe.tensor("input", batch)
    for name, tensor in activations.items():
        probe.tensor(name, tensor)
    probe.tensor("logits", logits)
    probe.tensor("softmax", probabilities)
    probe.bars(_CLASSES, probabilities[0].tolist(), probabilities=True)
    probe.image("模型输入切片", preview)
    probe.bar_image("未训练 V1 CNN 的类别概率")
    probe.result["details"]["trained_weights"] = False


def _v1_train_step(probe: _Probe) -> None:
    trainer = probe.module("engine.trainer")
    cnn = probe.module("models.simple_cnn")
    model = cnn.SimpleMuseDashCNN(num_classes=4, base_channels=8, dropout=0.0)
    previews = [_glyph(name).resize((64, 64), Image.Resampling.BILINEAR) for name in _CLASSES]
    images = torch.stack([_pixels(image) for image in previews]).permute(0, 3, 1, 2).float().div(255)
    targets = torch.arange(len(_CLASSES), dtype=torch.int64)
    loader = DataLoader(TensorDataset(images, targets), batch_size=len(targets))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    before = [param.detach().clone() for param in model.parameters()]
    seen = {}

    def save_logits(_module, _args, value: torch.Tensor) -> None:
        seen["logits"] = value.detach()

    with model.register_forward_hook(save_logits):
        metrics = trainer.train_one_epoch(
            model, loader, nn.CrossEntropyLoss(), optimizer, _CPU,
            use_amp=False, grad_clip_norm=None,
        )
    grads = torch.cat([param.grad.detach().flatten() for param in model.parameters() if param.grad is not None])
    delta = torch.cat([
        (param.detach() - old).flatten()
        for param, old in zip(model.parameters(), before, strict=True)
    ])
    grad_norm = float(grads.norm())
    update_norm = float(delta.norm())
    loss = float(metrics["train_loss"])
    accuracy = float(metrics["train_acc"])

    probe.tensor("images", images)
    probe.tensor("targets", targets)
    probe.tensor("logits", seen["logits"])
    probe.tensor("grad_norm", grads.norm())
    probe.bars(("loss", "grad norm", "update norm"), (loss, grad_norm, update_norm))
    probe.bar_image("单批训练的损失、梯度范数和参数更新量")
    for name, image in zip(_CLASSES, previews, strict=True):
        probe.image(f"单批训练样本 · {name}", image)
    probe.result["details"].update({
        "train_loss": loss, "train_acc": accuracy, "grad_norm": grad_norm,
        "parameter_update_norm": update_norm, "steps": 1, "amp_enabled": False,
    })


def _game_frame(upper: str, lower: str) -> Image.Image:
    frame = Image.new("RGB", (1280, 720), "#111a31")
    draw = ImageDraw.Draw(frame)
    for y in (200, 430):
        draw.rounded_rectangle((112, y + 18, 1180, y + 77), radius=26, fill="#293967")
        draw.line((120, y + 48, 1170, y + 48), fill="#536a9f", width=3)
    frame.paste(_glyph(upper), (320, 200))
    frame.paste(_glyph(lower), (320, 430))
    return frame


def _v1_live_perception(probe: _Probe) -> None:
    evaluator = probe.module("engine.evaluator", shared=True)
    cnn = probe.module("models.simple_cnn")
    transforms = probe.module("data.transforms")
    frame = _game_frame("hit", "hold")
    frame_bgr = np.asarray(frame)[:, :, ::-1].copy()
    upper = evaluator.ROIBox(320, 200, 96, 96)
    lower = evaluator.ROIBox(320, 430, 96, 96)
    model = cnn.SimpleMuseDashCNN(num_classes=4, base_channels=32)
    perception = evaluator.WindowClassifierPerception(
        model, transforms.build_eval_transform(image_size=64), upper, lower, device=_CPU,
    )
    observed = {}

    def capture(_module, args, logits: torch.Tensor) -> None:
        observed["roi_batch"] = args[0]
        observed["logits"] = logits

    with model.register_forward_hook(capture):
        result = perception.predict(frame_bgr)

    upper_bgr = upper.crop(frame_bgr)
    lower_bgr = lower.crop(frame_bgr)
    probabilities = torch.tensor((result.upper.probabilities, result.lower.probabilities))
    probe.tensor("frame_bgr", torch.from_numpy(frame_bgr))
    probe.tensor("roi_batch", observed["roi_batch"])
    probe.tensor("logits", observed["logits"])
    probe.tensor("lane_probabilities", probabilities)
    probe.bars(
        [f"{lane} {name}" for lane in ("upper", "lower") for name in _CLASSES],
        probabilities.flatten().tolist(),
        probabilities=True,
    )
    probe.image("1280×720 合成帧预览", frame.resize((640, 360), Image.Resampling.BILINEAR))
    probe.image("上轨 ROI · 模拟 hit", Image.fromarray(upper_bgr[:, :, ::-1]))
    probe.image("下轨 ROI · 模拟 hold", Image.fromarray(lower_bgr[:, :, ::-1]))
    probe.result["details"].update({
        "upper": asdict(result.upper), "lower": asdict(result.lower),
        "upper_roi": upper.to_dict(), "lower_roi": lower.to_dict(),
        "inference_ms": float(result.inference_ms), "trained_weights": False,
    })


def _v1_live_controller(probe: _Probe) -> None:
    module = probe.module("controller.v1_rule_controller", shared=True)
    controller = module.V1RuleController(
        confidence_threshold=0.65,
        consecutive_confirm_frames=1,
        hold_release_grace_frames=2,
        dodge_gear_by_opposite_lane=True,
    )
    timeline = (
        (0, "hit", "empty"), (16, "hit", "hold"), (32, "empty", "hold"),
        (48, "empty", "empty"), (64, "empty", "empty"),
        (80, "gear", "empty"), (96, "gear", "empty"),
    )
    indices = torch.tensor([[_CLASSES.index(upper), _CLASSES.index(lower)] for _, upper, lower in timeline])
    probabilities = torch.full((len(timeline), 2, len(_CLASSES)), 0.01)
    probabilities.scatter_(2, indices.unsqueeze(2), 0.97)
    records = []

    def prediction(vector: torch.Tensor):
        class_id = int(vector.argmax())
        return module.LanePrediction(class_id, _CLASSES[class_id], float(vector[class_id]), tuple(vector.tolist()))

    for index, (timestamp, upper, lower) in enumerate(timeline):
        frame_result = module.PerceptionResult(
            upper=prediction(probabilities[index, 0]),
            lower=prediction(probabilities[index, 1]),
        )
        actions = controller.decide(frame_result, float(timestamp))
        records.append({
            "timestamp_ms": timestamp,
            "upper": upper,
            "lower": lower,
            "actions": [asdict(action) for action in actions.actions],
        })

    counts = torch.tensor([len(record["actions"]) for record in records], dtype=torch.int64)
    probe.tensor("lane_probabilities", probabilities)
    probe.tensor("actions_per_frame", counts)
    probe.bars([f"{timestamp} ms" for timestamp, _, _ in timeline], counts.tolist())
    probe.bar_image("每帧生成的按键指令数")
    for upper, lower in (("hit", "empty"), ("hit", "hold"), ("gear", "empty")):
        frame = _game_frame(upper, lower)
        probe.image(f"场景 · 上轨 {upper} / 下轨 {lower}", frame.resize((480, 270)))
    probe.result["details"].update({"timeline": records, "source_file": "src/controller/v1_rule_controller.py"})


# 参考 Notebook 用内建实现。实机控制器是仓库共享的完成态代码，
# 参考模式使用预先构造的概率序列驱动它。
_PROBES = {
    "lab01_preprocess": (_lab01_preprocess, "builtin"),
    "lab01_autograd": (_lab01_autograd, "builtin"),
    "lab02_dataloader": (_lab02_dataloader, "builtin"),
    "lab02_mlp": (_lab02_mlp, "builtin"),
    "lab03_cnn_stages": (_lab03_cnn_stages, "builtin"),
    "lab03_feature_maps": (_lab03_feature_maps, "builtin"),
    "v1_dataset_weights": (_v1_dataset_weights, "solution"),
    "v1_transforms": (_v1_transforms, "solution"),
    "v1_cnn_forward": (_v1_cnn_forward, "solution"),
    "v1_train_step": (_v1_train_step, "solution"),
    "v1_live_perception": (_v1_live_perception, "solution"),
    "v1_live_controller": (_v1_live_controller, "builtin"),
}

_SOURCE_NAMES = {
    "learner": "学习者代码",
    "solution": "solutions/ 参考实现",
    "builtin": "内建参考样例",
}


def list_probe_ids() -> list[str]:
    return list(_PROBES)


def run_probe(
    probe_id: str,
    mode: str = "auto",
    project_root: Path | str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": False,
        "probe_id": probe_id,
        "source_used": "builtin",
        "learner_not_implemented": False,
        "message": "",
        "error": "",
        "tensors": [],
        "images": [],
        "bars": [],
        "details": {},
    }
    if mode not in ("auto", "learner", "solution"):
        result["error"] = "无效的探测模式。请选择 auto、learner 或 solution。"
        return result
    if not isinstance(probe_id, str) or probe_id not in _PROBES:
        result["error"] = f"未知探测 ID：{probe_id}"
        return result

    handler, reference_source = _PROBES[probe_id]
    result["source_used"] = reference_source if mode == "solution" else "learner"
    try:
        root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[2]
        with _PROBE_LOCK, ExitStack() as stack, torch.random.fork_rng(devices=[]):
            previous_threads = torch.get_num_threads()
            if previous_threads != 1:
                torch.set_num_threads(1)
                stack.callback(torch.set_num_threads, previous_threads)
            torch.random.default_generator.manual_seed(42)
            handler(_Probe(root, mode, result, stack))
            json.dumps(result, allow_nan=False)

        result["ok"] = True
        if not result["message"]:
            result["message"] = f"已使用{_SOURCE_NAMES[result['source_used']]}在 CPU 上完成样本探测。"
    except NotImplementedError as exc:
        if mode in ("auto", "learner"):
            result["learner_not_implemented"] = True
            result["error"] = f"学习者代码尚未实现此步骤：{exc or '存在待完成的任务。'}"
        else:
            result["error"] = f"参考实现中的步骤尚不可用：{exc or '缺少实现。'}"
    except Exception as exc:
        result["error"] = f"探测运行失败（{type(exc).__name__}）：{exc}"

    if not result["ok"]:
        result["message"] = "探测未完成。"
        result["tensors"].clear()
        result["images"].clear()
        result["bars"].clear()
        result["details"].clear()
    return result

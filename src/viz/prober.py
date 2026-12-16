"""四个离线实验。只使用合成输入，不连接截屏和按键设备。"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .progress import ApiError, check_revision
from .tracer import CPU, _glyph, _pixels, _png, reference_module

_CLASSES = ("empty", "hit", "gear", "hold")


def _image(key, label, image):
    return dict(id=key, label=label, data_url=_png(image))


def _frame(key, **values):
    return dict(id=key, values=values)


def _layout(root):
    pics = [_glyph("hit"), _glyph("hold")]
    raw = torch.stack([_pixels(pic) for pic in pics])
    spot = torch.zeros((1, 2, 3, 3), dtype=torch.uint8)
    spot[0, 1, 2] = torch.tensor([51, 102, 255])

    def preprocess(batch):
        return batch.permute(0, 3, 1, 2).float() / 255

    output, mapped = preprocess(raw), preprocess(spot)
    restored = (output.permute(0, 2, 3, 1) * 255).round().byte()
    frame = _frame("layout", before_shape=list(raw.shape), after_shape=list(output.shape),
                   spot_shape_in=list(spot.shape), spot_shape_out=list(mapped.shape),
                   index_in=[0,1,2], index_out=[0,1,2], rgb_in=spot[0,1,2].tolist(),
                   rgb_out=[round(v, 6) for v in mapped[0,:,1,2].tolist()],
                   matches=torch.equal(raw, restored) and torch.equal(spot[0,1,2], mapped[0,:,1,2]*255))
    return [frame], [_image("hit", "单击音符", pics[0]), _image("hold", "长按音符", pics[1]),
                     _image("reconstructed", "换轴后还原的图片", Image.fromarray(restored[0].numpy()))]


def _autograd(root):
    lr = .05
    x = torch.linspace(-2, 2, 128)
    y = 3.5 * x - 1.2
    grid = torch.linspace(-1, 6, 41)
    curve = ((grid[:, None] * x - y) ** 2).mean(1)
    w, b = (torch.zeros(1, requires_grad=True) for _ in range(2))
    steps = []
    for step in range(201):
        loss = ((w * x + b - y) ** 2).mean()
        loss.backward()
        if step == 1 or step % 5 == 0:
            steps.append(dict(step=step, w=w.item(), b=b.item(), loss=loss.item(),
                              w_grad=w.grad.item(), b_grad=b.grad.item()))
        if step < 200:
            with torch.no_grad():
                w -= lr * w.grad
                b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()
    fit = _frame("fit", lr=lr, true_w=3.5, true_b=-1.2, x=x.tolist(), y=y.tolist(), highlight_index=127,
                 parabola_b0=dict(w_grid=grid.tolist(), loss_grid=curve.tolist()), steps=steps)
    demo = torch.tensor([1.0], requires_grad=True)
    initial = demo.item()
    (3 * demo).backward()
    first = demo.grad.item()
    (3 * demo).backward()
    combined = demo.grad.item()
    demo.grad.zero_()
    (3 * demo).backward()
    accumulate = _frame("accumulate", demo_value=initial, factor=3., first_grad=first,
                        added_grad=combined-first, without_clear=combined, with_clear=demo.grad.item(),
                        demo_value_after=demo.item())
    return [fit, accumulate], []


def _game_frame(upper: str, lower: str) -> Image.Image:
    frame = Image.new("RGB", (1280, 720), "#111a31")
    draw = ImageDraw.Draw(frame)
    for y in (200, 430):
        draw.rounded_rectangle((112, y + 18, 1180, y + 77), radius=26, fill="#293967")
        draw.line((120, y + 48, 1170, y + 48), fill="#536a9f", width=3)
    frame.paste(_glyph(upper), (320, 200))
    frame.paste(_glyph(lower), (320, 430))
    return frame


def _perception(root):
    evaluator = reference_module(root, "live", "evaluator")
    cnn = reference_module(root, "v1", "model")
    transforms = reference_module(root, "v1", "transforms")
    frame = _game_frame("hit", "hold")
    frame_bgr = np.asarray(frame)[:, :, ::-1].copy()
    upper = evaluator.ROIBox(320, 200, 96, 96)
    lower = evaluator.ROIBox(320, 430, 96, 96)
    model = cnn.SimpleMuseDashCNN(num_classes=4, base_channels=32)
    perception = evaluator.WindowClassifierPerception(
        model, transforms.build_eval_transform(image_size=64), upper, lower, device=CPU,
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
    boxes = [dict(lane=lane, x=box.x, y=box.y, width=box.width, height=box.height, simulated=kind)
             for lane, box, kind in (("upper", upper, "hit"), ("lower", lower, "hold"))]
    lanes = _frame("lanes", frame_shape=list(frame_bgr.shape), batch_shape=list(observed["roi_batch"].shape),
                   classes=list(_CLASSES), boxes=boxes, logits=observed["logits"].tolist(),
                   probs=probabilities.tolist(), trained_weights=False)
    return [lanes], [_image("frame", "双轨画面", frame.resize((640,360))),
                     _image("upper_crop", "上轨切片", Image.fromarray(upper_bgr[:,:,::-1])),
                     _image("lower_crop", "下轨切片", Image.fromarray(lower_bgr[:,:,::-1]))]


def _controller(root):
    module = reference_module(root, "live", "controller")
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

    def state():
        upper, lower = controller._states["upper"], controller._states["lower"]
        return dict(upper_holding=upper.is_holding, lower_holding=lower.is_holding,
                    lower_miss=lower.hold_miss_frames, upper_gear_latched=upper.gear_latched)

    explanations = ["上轨出现单击音符，短按一次。", "上轨仍在冷却，下轨开始长按。",
                    "下轨长按还在，保持按住就好。", "下轨刚漏掉一帧，先不松手。",
                    "连续两帧没看到长按，松开下轨。", "上轨出现齿轮，短按下轨躲避。",
                    "这个齿轮已经躲过，不重复按键。"]
    for index, (timestamp, upper, lower) in enumerate(timeline):
        frame_result = module.PerceptionResult(
            upper=prediction(probabilities[index, 0]),
            lower=prediction(probabilities[index, 1]),
        )
        before = state()
        actions = controller.decide(frame_result, float(timestamp))
        records.append(dict(timestamp_ms=timestamp, upper=upper, lower=lower, state_before=before,
                            state_after=state(), explain=explanations[index],
                            actions=[dict(lane=a.lane, key=a.key, action=a.action, reason=a.reason)
                                     for a in actions.actions]))
    config = {k:getattr(controller,k) for k in ("confidence_threshold", "hold_release_grace_frames",
                                                "hit_cooldown_ms", "gear_avoid_cooldown_ms")}
    return [_frame("timeline", config=config, rows=records)], []


_PROBES = {"lab01_preprocess": _layout, "lab01_autograd": _autograd,
           "v1_live_perception": _perception, "v1_live_controller": _controller}


def list_probe_ids():
    return list(_PROBES)


@lru_cache(16)
def _probe(root, probe_id, rev):
    with torch.random.fork_rng(devices=[]):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(42)
            frames, images = _PROBES[probe_id](root)
        finally:
            torch.set_num_threads(threads)
    return dict(schema_version=4, revision=rev, probe_id=probe_id, frames=frames, images=images)


def run_probe(probe_id, project_root, revision=None):
    if not isinstance(probe_id, str) or probe_id not in _PROBES:
        raise ApiError(400, "bad_request", "请选择课程中的实验。")
    root = Path(project_root).resolve()
    rev = check_revision(root, revision)
    result = _probe(root, probe_id, rev)
    check_revision(root, rev)
    return result

"""按保存后的代码扫描进度，Notebook 执行次数与历史输出不参与判定。"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .course import DATASET, LAB01, LAB02, LAB03, LIVE, MODEL, TRAINER, TRANSFORMS, TASKS

_DEFAULT_NOTES = {
    "completed": "已找到实现。",
    "in_progress": "已填写部分实现，仍有待完成的任务。",
    "upcoming": "尚待填写学习任务。",
    "ready": "此节点由仓库提供，已就绪。",
}

_SOURCE_TARGETS = {
    DATASET: {
        "musedash_dataset": (
            "MuseDashWindowDataset._scan_samples",
            "MuseDashWindowDataset.__len__",
            "MuseDashWindowDataset.__getitem__",
        ),
        "class_weights": ("compute_class_weights",),
    },
    TRANSFORMS: {
        "v1_transforms": ("build_train_transform", "build_eval_transform"),
    },
    MODEL: {
        "simple_musedash_cnn": (
            "ConvBlock.__init__", "ConvBlock.forward",
            "SimpleMuseDashCNN.__init__", "SimpleMuseDashCNN.forward",
        ),
    },
    TRAINER: {
        "trainer_amp_loop": ("train_one_epoch",),
        "checkpoint_eval": ("evaluate_one_epoch",),
    },
}

_SCOPE_BOUNDARIES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _read_notebook(path: Path) -> tuple[list[ast.Module], list[str]]:
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        raise ValueError("Notebook 缺少 cells 列表。")

    trees = []
    errors = []
    for number, cell in enumerate(cells, 1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            source = "".join(source)
        if not isinstance(source, str):
            errors.append(f"第 {number} 个代码单元的 source 格式无效")
            continue
        try:
            tree = ast.parse(source, filename=f"{path}#cell-{number}")
            tree.cell = number
            trees.append(tree)
        except SyntaxError as exc:
            errors.append(f"第 {number} 个代码单元第 {exc.lineno} 行有语法错误")
    return trees, errors


def _walk_scope(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    for node in nodes:
        yield node
        if not isinstance(node, _SCOPE_BOUNDARIES):
            yield from _walk_scope(ast.iter_child_nodes(node))


def _target_names(target: ast.AST) -> Iterator[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        yield f"{target.value.id}.{target.attr}"
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            yield from _target_names(item)


def _assignments(nodes: Iterable[ast.AST]) -> Iterator[tuple[str, ast.Assign | ast.AnnAssign]]:
    for node in _walk_scope(nodes):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            for name in _target_names(target):
                yield name, node


def _values(nodes: Iterable[ast.AST]) -> dict[str, ast.expr | None]:
    return {name: assignment.value for name, assignment in _assignments(nodes)}


def _filled(node: ast.expr | None) -> bool:
    return node is not None and not (
        isinstance(node, ast.Constant) and (node.value is None or node.value is Ellipsis)
    )


def _definition(bodies: Iterable[list[ast.stmt]], name: str) -> ast.AST | None:
    found = None
    for body in bodies:
        for node in body:
            if isinstance(node, _DEFINITIONS) and node.name == name:
                found = node
    return found


def _symbol(tree: ast.Module, path: str) -> ast.AST | None:
    definition = _definition([tree.body], path.split(".")[0])
    for component in path.split(".")[1:]:
        if not isinstance(definition, ast.ClassDef):
            return None
        definition = _definition([definition.body], component)
    return definition


def _is_stub(node):
    if not isinstance(node, ast.Raise):
        return False
    exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
    return (isinstance(exc, ast.Name) and exc.id == "NotImplementedError" or
            isinstance(exc, ast.Attribute) and exc.attr == "NotImplementedError")


def prune_unreachable(tree):
    """只裁掉同一语句列表内的尾部，分支中的 return 不会截断外层。"""
    lines = []
    for node in ast.walk(tree):
        for _, block in ast.iter_fields(node):
            if not isinstance(block, list):
                continue
            for i, stmt in enumerate(block):
                if isinstance(stmt, (ast.Return, ast.Raise)):
                    lines.extend(n.lineno for dead in block[i + 1:] for n in ast.walk(dead) if _is_stub(n))
                    del block[i + 1:]
                    break
    return lines


def _has_stub(nodes):
    return any(_is_stub(n) for root in nodes for n in ast.walk(root))


def _is_placeholder_stmt(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Pass):
        return True
    if (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and (isinstance(statement.value.value, str) or statement.value.value is Ellipsis)
    ):
        return True
    if isinstance(statement, ast.Return) and (
        statement.value is None
        or (isinstance(statement.value, ast.Constant) and statement.value.value is None)
    ):
        return True
    return False


def _code_status(node: ast.AST | None) -> str:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return "upcoming"
    meaningful = any(not _is_placeholder_stmt(statement) for statement in node.body)
    return "completed" if meaningful and not _has_stub(node.body) else "upcoming"


def _lab02_train_status(node: ast.AST | None) -> dict[str, str]:
    base = _code_status(node)
    if base != "completed" or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _entry(base)
    calls = _calls(node.body)
    has_backward = any(call.endswith("backward") for call in calls)
    has_step = any(call.endswith(".step") or call == "step" for call in calls)
    has_zero = any("zero_grad" in call for call in calls)
    if has_backward and has_step and has_zero:
        return _entry("completed")
    return _entry("in_progress", "已填写部分 train_one_epoch 逻辑，请补全清梯度、反传与参数更新闭环。")


def _lab02_eval_status(node: ast.AST | None) -> dict[str, str]:
    base = _code_status(node)
    if base != "completed" or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return _entry(base)
    has_loop = any(isinstance(item, (ast.For, ast.AsyncFor, ast.GeneratorExp, ast.ListComp)) for item in ast.walk(node))
    has_return = any(
        isinstance(item, ast.Return)
        and item.value is not None
        and not (isinstance(item.value, ast.Constant) and item.value.value is None)
        for item in ast.walk(node)
    )
    if has_loop and has_return:
        return _entry("completed")
    return _entry("in_progress", "已填写部分 evaluate 逻辑，请补全遍历验证集并返回评估指标。")


def _combine(*states: str) -> str:
    if all(state == "completed" for state in states):
        return "completed"
    if any(state in {"completed", "in_progress"} for state in states):
        return "in_progress"
    return "upcoming"


def _entry(status: str, note: str | None = None) -> dict[str, str]:
    return {"status": status, "note": note or _DEFAULT_NOTES[status]}


def _presence(found: bool, blocked: bool = False) -> str:
    if not found:
        return "upcoming"
    return "in_progress" if blocked else "completed"


def _training_loop(trees: list[ast.Module], anchor: str) -> ast.For | None:
    loop = None
    for tree in trees:
        if not _filled(_values(tree.body).get(anchor)):
            continue
        for statement in tree.body:
            if isinstance(statement, ast.For):
                loop = statement
    return loop


def _calls(nodes: Iterable[ast.AST]) -> set[str]:
    return {ast.unparse(node.func) for node in _walk_scope(nodes) if isinstance(node, ast.Call)}


def _scan_lab01(trees: list[ast.Module]) -> dict[str, dict[str, str]]:
    bindings = _values(trees)
    manual = _training_loop(trees, "w")
    wrapped = _training_loop(trees, "optimizer")
    manual_body = manual.body if manual else []
    wrapped_body = wrapped.body if wrapped else []
    values = _values(manual_body)
    calls = _calls(manual_body)
    blocked = _has_stub(manual_body)
    updates = {
        name
        for node in _walk_scope(manual_body)
        if isinstance(node, ast.AugAssign)
        for name in _target_names(node.target)
    }
    updates.update(values)
    updates.update(name.removesuffix(".sub_") for name in calls if name.endswith(".sub_"))
    clears = all(
        f"{name}.grad.zero_" in calls or f"{name}.grad" in values
        for name in ("w", "b")
    )
    manual_sgd = _presence({"w", "b"} <= updates and clears, blocked)
    wrapped_sgd = _presence(
        {"optimizer.zero_grad", "loss.backward", "optimizer.step"} <= _calls(wrapped_body),
        _has_stub(wrapped_body),
    )
    return {
        "raw_nhwc_tensor": _entry(_presence(_filled(bindings.get("raw_batch")))),
        "preprocess_batch": _entry(_code_status(_definition([tree.body for tree in trees], "preprocess_batch"))),
        "linear_forward": _entry(_presence(_filled(values.get("y_pred")), blocked)),
        "mse_loss": _entry(_presence(_filled(values.get("loss")), blocked)),
        "autograd_backward": _entry(_presence("loss.backward" in calls, blocked)),
        "sgd_step": _entry(_combine(manual_sgd, wrapped_sgd)),
    }


def _val_shuffles(value: ast.expr | None) -> bool:
    if not isinstance(value, ast.Call):
        return False
    for keyword in value.keywords:
        if keyword.arg == "shuffle":
            return isinstance(keyword.value, ast.Constant) and keyword.value.value is True
    if len(value.args) > 2:
        argument = value.args[2]
        return isinstance(argument, ast.Constant) and argument.value is True
    return False


def _methods(node: ast.AST | None, *names: str) -> list[ast.AST | None]:
    return [_definition([node.body], name) if isinstance(node, ast.ClassDef) else None for name in names]


def _scan_lab02(trees: list[ast.Module]) -> dict[str, dict[str, str]]:
    bindings = _values(trees)
    bodies = [tree.body for tree in trees]
    val_loader = bindings.get("val_loader")
    loaders = _entry(_combine(
        _presence(_filled(bindings.get("train_loader"))),
        _presence(_filled(val_loader)),
    ))
    if _val_shuffles(val_loader):
        loaders = _entry("in_progress", "提示：val_loader 当前为 shuffle=True，建议改为 False。")

    mlp_methods = _methods(_definition(bodies, "SimpleMLP"), "__init__", "forward")
    return {
        "fashion_dataset": _entry(_combine(*(
            _presence(_filled(bindings.get(name))) for name in ("train_ds", "val_ds")
        ))),
        "dataloader_batch": loaders,
        "simple_mlp": _entry(_combine(*map(_code_status, mlp_methods))),
        "cross_entropy": _entry(_presence(_filled(bindings.get("criterion")))),
        "train_loop": _lab02_train_status(_definition(bodies, "train_one_epoch")),
        "eval_loop": _lab02_eval_status(_definition(bodies, "evaluate")),
    }


def _scan_lab03(trees: list[ast.Module]) -> dict[str, dict[str, str]]:
    bindings = _values(trees)
    cnn = _definition([tree.body for tree in trees], "MiniCIFARCNN")
    initializer, forward = _methods(cnn, "__init__", "forward")
    body = initializer.body if isinstance(initializer, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
    layers = _values(body)
    blocked = _has_stub(body)
    transform_status = _combine(*(
        _presence(_filled(bindings.get(name))) for name in ("train_tf", "eval_tf")
    ))

    return {
        "cifar_transforms": _entry("ready" if transform_status == "completed" else transform_status),
        "conv_stage1": _entry(_combine(
            _presence(_filled(layers.get("self.stage1")), blocked),
            _presence(_filled(bindings.get("fmap"))),
        )),
        "conv_stage2_3": _entry(_combine(*(
            _presence(_filled(layers.get(f"self.{name}")), blocked) for name in ("stage2", "stage3")
        ))),
        "adaptive_avg_pool": _entry(_presence(_filled(layers.get("self.pool")), blocked)),
        "linear_head": _entry(_combine(
            _presence(_filled(layers.get("self.head")), blocked),
            _code_status(forward),
            _presence(_filled(bindings.get("expected_spatial_after_4_pools"))),
        )),
    }


_NOTEBOOK_TARGETS = {
    LAB01: _scan_lab01,
    LAB02: _scan_lab02,
    LAB03: _scan_lab03,
}


def scan_progress(project_root: Path | str) -> dict[str, Any]:
    """扫描教学任务。总体分母只计入需要学习者完成的节点。"""
    root = Path(project_root)
    residuals = []
    node_status = {task: _entry("ready" if stage == LIVE else "upcoming")
                   for stage, tasks in TASKS.items() for task in tasks}

    def prune(node, task, cell=None):
        if node:
            for line in prune_unreachable(node):
                residuals.append(dict(task_id=task, file=relative, cell=cell, line=line))

    for relative, scan in _NOTEBOOK_TARGETS.items():
        try:
            trees, errors = _read_notebook(root / relative)
        except (OSError, UnicodeError, ValueError):
            trees, errors = [], ["无法读取 Notebook"]
        symbols = {LAB01: {"preprocess_batch": "preprocess_batch"},
                   LAB02: {"SimpleMLP": "simple_mlp", "train_one_epoch": "train_loop", "evaluate": "eval_loop"},
                   LAB03: {"MiniCIFARCNN.__init__": "conv_stage1", "MiniCIFARCNN.forward": "linear_head"}}
        for symbol, task in symbols[relative].items():
            for tree in reversed(trees):
                node = _symbol(tree, symbol)
                if node:
                    prune(node, task, tree.cell)
                    break
        statuses = scan(trees)
        if errors:
            for entry in statuses.values():
                if entry["status"] == "upcoming":
                    entry["note"] = f"{entry['note']} {errors[0]}。"
        node_status.update(statuses)

    for relative, targets in _SOURCE_TARGETS.items():
        try:
            tree = ast.parse((root / relative).read_text(encoding="utf-8-sig"), filename=relative)
        except (OSError, UnicodeError, SyntaxError, ValueError):
            node_status.update({
                node_id: _entry("upcoming", f"暂时无法扫描 {relative}")
                for node_id in targets
            })
            continue

        for node_id, symbols in targets.items():
            for symbol in symbols:
                prune(_symbol(tree, symbol), node_id)
            node_status[node_id] = _entry(_combine(*(
                _code_status(_symbol(tree, symbol)) for symbol in symbols
            )))

    stage_summary = {}
    for stage_id, tasks in TASKS.items():
        states = [node_status[t]["status"] for t in tasks]
        completed = states.count("completed")
        ready = states.count("ready")
        total = len(states)
        if ready == total:
            status = "ready"
            note = "基础设施已就绪。"
        else:
            status = _combine(*(state for state in states if state != "ready"))
            note = f"已完成 {completed}/{total - ready} 个学习节点。"
        stage_summary[stage_id] = {
            "status": status,
            "completed": completed,
            "total": total,
            "note": note,
        }

    recommended = next(
        (stage_id for stage_id, entry in stage_summary.items()
         if entry["status"] in {"in_progress", "upcoming"}),
        LIVE,
    )
    completed = sum(entry["status"] == "completed" for entry in node_status.values())
    total = sum(entry["status"] != "ready" for entry in node_status.values())
    return {
        "node_status": node_status,
        "residual_placeholders": residuals,
        "stage_summary": stage_summary,
        "recommended_stage_id": recommended,
        "overall": {
            "completed": completed,
            "total": total,
            "percent": round(100 * completed / total) if total else 100,
        },
    }

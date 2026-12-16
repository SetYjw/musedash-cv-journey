"""白名单文档、词法作用域和浏览器使用的 UTF-16 坐标。"""

import ast
import builtins
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path


V1_FILES = {"dataset": "data/dataset.py", "transforms": "data/transforms.py",
            "model": "models/simple_cnn.py", "trainer": "engine/trainer.py"}
SNIPPETS = "src/viz/examples/lab01_snippets.py"
FILES = {
    "lab02": {"main": "src/viz/examples/lab02.py"},
    "lab03": {"main": "src/viz/examples/lab03.py"},
    "v1": {"main": "scripts/train.py", **{k: "solutions/" + v for k, v in V1_FILES.items()}},
    "lab01": dict.fromkeys(("layout", "fit", "accumulate"), SNIPPETS),
    "live": {"evaluator": "src/engine/evaluator.py", "controller": "src/controller/v1_rule_controller.py"},
}
ENTRY = {"main": ("run_training",), "dataset": ("MuseDashWindowDataset", "compute_class_weights"),
         "transforms": ("build_train_transform", "build_eval_transform"),
         "model": ("ConvBlock", "SimpleMuseDashCNN", "build_model"),
         "trainer": ("train_one_epoch", "evaluate_one_epoch")}
SCOPES = {"train_one_epoch": "train", "evaluate": "eval", "evaluate_one_epoch": "eval",
          "run_training": "main"}
DEFS = (ast.ClassDef, ast.FunctionDef)


def checked(root, relative):
    from .progress import ApiError
    path = root / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved != path:
        raise ApiError(403, "forbidden_path", "文件不在允许的目录中。")
    return resolved


def utf16(line, offset):
    return len(line.encode()[:offset].decode().encode("utf-16-le")) // 2


class Index(ast.NodeVisitor):
    """记录每个名字的定义及使用。Notebook 顶层对应脚本 main。"""

    def __init__(self, stage, doc, text, tree):
        self.stage, self.doc = stage, doc
        self.lines = text.splitlines()
        self.anchors, self.names, self.links = {}, {}, []
        self.items, self.statements = [], {}
        self.keys, self.enclosing, self.function = {}, {}, None
        self.scope, self.owner = "main", None
        self.aliases = {}
        self.ambiguous = set()
        self.calls = set()
        self.globals = {n.name for n in tree.body if isinstance(n, DEFS)}
        self.globals.update(a.asname or a.name for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
                            for a in n.names)
        for node in tree.body:
            if stage == "v1" and (not isinstance(node, DEFS) or node.name not in ENTRY[doc]):
                continue
            self.visit(node)
        self.items.sort(key=lambda o: (o["line"], o["col"]))

    def span(self, node, name=None):
        line, end = node.lineno, node.end_lineno
        start, stop = node.col_offset, node.end_col_offset
        if name:
            width = len(name.encode())
            if isinstance(node, (ast.Attribute, ast.alias)):
                start, line = stop - width, end
            else:
                if isinstance(node, DEFS):
                    start = self.lines[line-1].encode().index(name.encode(), start + (6 if isinstance(node, ast.ClassDef) else 4))
                stop, end = start + width, line
        return dict(line=line, end_line=end, col=utf16(self.lines[line-1], start),
                    end_col=utf16(self.lines[end-1], stop))

    def visit(self, node):
        if isinstance(node, ast.stmt):
            old = getattr(self, "stmt", None)
            self.stmt = node
            self.enclosing[node] = self.function
            super().visit(node)
            self.stmt = old
        else:
            super().visit(node)

    def add(self, node, name, kind, scope=None, write=False):
        key = (scope or self.scope) + "." + self.aliases.get(name, name)
        self.keys[node] = key
        role = "write" if write else "read"
        self.items.append(dict(symbol=key, role=role, **self.span(node, name)))
        self.statements.setdefault(self.stmt, []).append((key, role))
        if key not in self.names or (write and self.names[key][1] == "value" and kind != "value"):
            self.names[key] = (name, kind, self.scope)
            anchor = node if isinstance(node, ast.arg) else self.stmt
            self.anchors[key] = self.span(anchor)

    def visit_AugAssign(self, node):
        # 「x += …」单独成锚点，供「到哪去」指向累加的那一行。
        if isinstance(node.target, ast.Name):
            self.anchors.setdefault(f"{self.scope}.{node.target.id}+=", self.span(node))
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.add(node, node.name, "class", self.doc, True)
        old, self.owner = self.owner, node.name
        previous, self.scope = self.scope, node.name
        self.generic_visit(node)
        self.scope, self.owner = previous, old

    def visit_FunctionDef(self, node):
        self.add(node, node.name, "function", self.owner or self.doc, True)
        previous, aliases = self.scope, self.aliases
        outer, self.function = self.function, self.keys[node]
        self.scope = (self.owner + "." if self.owner else "") + SCOPES.get(node.name, node.name)
        self.aliases = {}
        if self.scope in ("train", "eval"):
            loops = [n for n in ast.walk(node) if isinstance(n, ast.For) and isinstance(n.iter, ast.Name)
                     and n.iter.id == "loader" and isinstance(n.target, ast.Tuple) and len(n.target.elts) == 2]
            if len(loops) > 1:
                self.ambiguous.add(self.scope)
            if len(loops) == 1 and all(isinstance(t, ast.Name) for t in loops[0].target.elts):
                self.aliases = dict(zip((t.id for t in loops[0].target.elts), ("images","labels")))
        self.generic_visit(node)
        self.scope, self.aliases = previous, aliases
        self.function = outer

    def visit_For(self, node):
        if (self.stage == "lab03" and isinstance(node.iter, ast.Name)
                and node.iter.id in ("train_loader", "val_loader") and isinstance(node.target, ast.Tuple)
                and len(node.target.elts) == 2 and all(isinstance(t, ast.Name) for t in node.target.elts)):
            previous = self.aliases
            self.aliases = dict(zip((t.id for t in node.target.elts), ("imgs", "labels")))
            self.generic_visit(node)
            self.aliases = previous
        else:
            self.generic_visit(node)

    def visit_arg(self, node):
        self.add(node, node.arg, "param", write=True)
        self.generic_visit(node)

    def visit_alias(self, node):
        self.add(node, node.asname or node.name, "module", self.doc, True)

    def visit_Name(self, node):
        if node.id in vars(builtins) or node.id == "_":
            return
        scope = self.doc if node.id in self.globals or node.id.isupper() else None
        self.add(node, node.id, "value", scope, isinstance(node.ctx, ast.Store))

    def visit_Attribute(self, node):
        self.visit(node.value)
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            self.add(node, node.attr, "module", self.owner, isinstance(node.ctx, ast.Store))
        elif isinstance(node.ctx, ast.Store):
            self.add(node, node.attr, "value", write=True)
        elif node in self.calls:
            # 不把 scheduler.step、scaler.step 和 optimizer.step 合为一张卡。
            receiver = node.value.id if isinstance(node.value, ast.Name) else ""
            scope = self.scope
            if node.attr == "step" and receiver != "optimizer":
                scope += "." + receiver
            self.add(node, node.attr, "function", scope)

    def visit_Call(self, node):
        self.calls.add(node.func)
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "mods" and isinstance(node.slice, ast.Constant):
            for doc, names in ENTRY.items():
                if node.slice.value in names:
                    pos = self.span(node)
                    self.links.append(dict(line=pos["line"], col=pos["col"], end_col=pos["end_col"],
                                           target_doc=doc, target_anchor=doc + "." + node.slice.value))
        self.generic_visit(node)


def index(stage, doc, text):
    tree = ast.parse(text)
    return Index(stage, doc, text, tree)


def _changed(text, base):
    # 以顶层定义划段，避免把内联循环的同名语句配到另一个函数。
    def blocks(source):
        lines = source.splitlines()
        start, key = 1, "imports"
        for node in ast.parse(source).body:
            if isinstance(node, DEFS):
                yield key, start, lines[start-1:node.lineno-1]
                start, key = node.lineno, node.name
        yield key, start, lines[start-1:]
    old = {key: lines for key, _, lines in blocks(base)}
    result = []
    for key, start, lines in blocks(text):
        diff = SequenceMatcher(None, old.get(key, []), lines, autojunk=False)
        for op, _, _, i, j in diff.get_opcodes():
            if op != "equal":
                result.extend(start+n for n in range(i,j) if lines[n].strip())
    # 两份实验的清零、损失、反传、更新写法相同，只是所在的函数不同。
    train = next((n for n in ast.parse(base).body if isinstance(n, ast.FunctionDef)
                  and n.name == "train_one_epoch"), None)
    if train:
        shared = {ast.dump(n) for n in ast.walk(train) if isinstance(n, (ast.Expr, ast.Assign))}
        same = {n.lineno for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Expr, ast.Assign))
                and ast.dump(n) in shared}
        result = [line for line in result if line not in same]
    return result


def _notebook(source, stage, target):
    from .scanner import _values
    name = target.split(".")[-1]
    if target.startswith("train."):
        name = "train_one_epoch"
    elif target.startswith("eval."):
        name = "evaluate"
    elif stage == "lab03" and name in {"backward", "step", "eval", "argmax", "logits", "loss", "val_acc", "epoch"}:
        name = "epoch"
    elif stage == "lab03" and name in {"train_ds", "val_ds"}:
        name = "train_loader"
    for number, cell in reversed(list(enumerate(json.loads(source)["cells"], 1))):
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell["source"])
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        matches = [n for n in tree.body if (isinstance(n, DEFS) and n.name == name)
                   or (isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == name)
                   or (isinstance(n, (ast.Assign, ast.AnnAssign)) and name in _values([n]))]
        if matches:
            return (number, code) if len(matches) == 1 else (None, "")
    return None, ""


def _sections(lines, anchors, steps, doc, tree):
    starts = {}
    titles = {step["id"]: step["short"] for step in steps}
    boundaries = {
        "main": "prep", "run_training": "prep", "_conv_block": "model", "SimpleMLP": "model",
        "MiniCIFARCNN": "model", "ConvBlock": "model", "SimpleMuseDashCNN": "model",
        "train_one_epoch": "train", "evaluate": "eval", "evaluate_one_epoch": "eval",
        "MuseDashWindowDataset": "prep", "build_train_transform": "prep", "compute_class_weights": "train",
    }
    for node in tree.body:
        if isinstance(node, DEFS) and node.name in boundaries and doc+"."+node.name in anchors:
            key = boundaries[node.name]
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            starts[start] = (key, titles[key])
    for anchor, key in (("main.train", "train"), ("main.model", "model"), ("main.cnn", "model"),
                        ("main.tr_stats", "train"), ("main.val_stats", "eval"), ("main.row", "record")):
        if anchor in anchors:
            starts[anchors[anchor]["line"]] = (key, titles[key])
    for step in steps:
        for sub in step["substeps"]:
            if sub["doc"] == doc and sub["anchor"] in anchors:
                starts[anchors[sub["anchor"]]["line"]] = (step["id"], step["short"])
    if not starts:
        return []
    result = []
    if isinstance(tree.body[0], (ast.Import, ast.ImportFrom)):
        starts[1] = ("prep", titles["prep"])
    for line, (key, title) in sorted(starts.items()):
        if result and result[-1]["id"] == key:
            result[-1]["outline_lines"].append(line)
            continue
        if result:
            result[-1]["end_line"] = line - 1
        result.append(dict(id=key, title=title, start_line=line,
                           end_line=len(lines), outline_lines=[line]))
    if "main.run_training" in anchors:
        result[-1]["end_line"] = anchors["main.run_training"]["end_line"]
    for section in result:
        start, end = section["start_line"], section["end_line"]
        signatures = [i for i in range(start, end+1) if lines[i-1].lstrip().startswith(("def ", "class ", "@", "#", "for ", "with "))]
        section["outline_lines"] = signatures or [start]
    return result


@lru_cache(64)
def _code(root, stage, doc, mode, step, rev):
    from .course import COURSE, LAB02, LAB03
    from .progress import ApiError
    from .scanner import prune_unreachable, _is_stub
    unit = next(u for u in COURSE["stages"] + COURSE["capsules"] if u["id"] == stage)
    steps = unit.get("steps", [])
    targets = {s["id"]: s["anchor"] for st in steps for s in st["substeps"]}
    targets.update({st["id"]: targets[st["default_substep"]] for st in steps})
    if step and step not in targets and step not in {q["id"] for q in unit.get("questions", [])}:
        raise ApiError(400, "bad_request", "请选择课程中的步骤。")
    target = targets.get(step, "main.run_training" if stage == "v1" else targets.get("prep"))
    file = FILES[stage][doc]
    if mode == "learner":
        if stage in ("lab02", "lab03"):
            file = LAB02 if stage == "lab02" else LAB03
        elif stage == "v1" and doc in V1_FILES:
            file = "src/" + V1_FILES[doc]
    result = dict(schema_version=4, revision=rev, stage=stage, doc=doc, mode=mode, file=file,
                  cell=None, start_line=1, status="unmapped", focus_anchor=None, text="", sections=[],
                  anchors={}, occurrences=[], cross_links=[], changed_lines=[], mask_ranges={}, todo_lines=[])
    try:
        text = checked(root, file).read_text("utf-8-sig")
        if file.endswith(".ipynb"):
            result["cell"], text = _notebook(text, stage, target)
        if not text:
            return result
        tree = ast.parse(text)
        if stage == "lab01":
            node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == doc)
            text = ast.literal_eval(node.value)
            result["start_line"] = node.lineno
            tree = ast.parse(text)
    except (OSError, ValueError, SyntaxError, KeyError, TypeError, AttributeError, StopIteration):
        if mode == "learner":
            return result
        raise ApiError(404, "not_found", "没有找到这份课程代码。") from None
    lines = text.splitlines()
    if stage in ("lab01", "live"):
        if stage == "live":
            names = ("_crop_to_tensor", "predict") if doc == "evaluator" else ("decide",)
            anchors = {n.name: dict(line=n.lineno, end_line=n.end_lineno, col=utf16(lines[n.lineno-1], n.col_offset),
                                     end_col=utf16(lines[n.end_lineno-1], n.end_col_offset))
                       for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names}
            if anchors:
                start = min(a["line"] for a in anchors.values())
                end = max(a["end_line"] for a in anchors.values())
                text = "\n".join(lines[start-1:end])
                result["start_line"] = start
                for pos in anchors.values():
                    pos["line"] -= start - 1
                    pos["end_line"] -= start - 1
            result.update(anchors=anchors, focus_anchor=next(iter(anchors), None))
        return dict(result, status="ok", text=text)
    idx = Index(stage, doc, text, tree)
    if file.endswith(".ipynb") and target.split(".")[0] in idx.ambiguous:
        return result
    symbols = unit["symbols"]
    anchors = {k:v for k,v in idx.anchors.items() if k in symbols or k.endswith("+=")}
    items = [o for o in idx.items if o["symbol"] in symbols]
    if file.endswith(".ipynb") and target not in anchors:
        if target == "main.val_acc" and "main.epoch" in anchors:
            anchors[target] = anchors["main.epoch"]
        elif target == "main.train_ds" and "main.train_loader" in anchors:
            anchors[target] = anchors["main.train_loader"]
        elif target.startswith(("train.", "eval.")):
            target = "main.train_one_epoch" if target.startswith("train.") else "main.evaluate"
        if target not in anchors:
            return result
    if not anchors and mode == "learner":
        return result
    sections = _sections(lines, anchors, steps, doc, tree)
    masks = {k: [dict(start_line=v["line"], end_line=v["end_line"])] for k,v in anchors.items()}
    for section in sections:
        masks.setdefault("section." + section["id"], []).append(
            dict(start_line=section["start_line"], end_line=section["end_line"]))
    if stage == "lab03" and mode == "reference":
        result["changed_lines"] = _changed(text, checked(root, FILES["lab02"]["main"]).read_text("utf-8-sig"))
    dead = prune_unreachable(tree)
    todo = [n.lineno for n in ast.walk(tree) if _is_stub(n) or isinstance(n, ast.Pass)]
    if mode == "learner" and file != FILES[stage][doc]:
        todo.extend(i for i, line in enumerate(lines,1) if "TODO" in line and i not in dead
                    and line.lstrip().startswith("#") and "NotImplementedError" not in line
                    and (not dead or todo))
    if file == FILES[stage][doc]:
        todo = []
    focus = target if target in anchors else next(iter(anchors), None)
    return dict(result, status="stub" if todo else "ok", text=text, focus_anchor=focus, sections=sections,
                anchors=anchors, occurrences=items, cross_links=idx.links, mask_ranges=masks, todo_lines=sorted(set(todo)))


def get_code(root, stage, doc, mode="reference", step=None, revision=None):
    from .progress import ApiError, check_revision
    if any(c in value for c in ("/", "\\", "..", ":") for value in (stage, doc)):
        raise ApiError(403, "forbidden_path", "请按课程中的文件名选择代码。")
    if stage not in FILES or doc not in FILES[stage] or mode not in ("reference", "learner"):
        raise ApiError(400, "bad_request", "请选择有效的阶段、文档和阅读模式。")
    root = Path(root).resolve()
    rev = check_revision(root, revision)
    result = _code(root, stage, doc, mode, step, rev)
    check_revision(root, rev)
    return result

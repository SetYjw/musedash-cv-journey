"""保存后的学习进度、文件版本与注册表片段。"""

import ast
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from textwrap import dedent
from pathlib import Path

import yaml

from .course import COURSE, SNIPPET_REGISTRY, STAGES
from .scanner import _symbol, _values, prune_unreachable, scan_progress

CONFIG = "configs/v1_train.yaml"
IDX = tuple(f"{split}-{name}-ubyte" for split in ("train","t10k") for name in ("images-idx3","labels-idx1"))
CIFAR = "labs/_lab_data/cifar-10-batches-py"
FILES = sorted({v[0] for v in SNIPPET_REGISTRY.values()} | {CONFIG})


class ApiError(Exception):
    def __init__(self, status, code, message, **extra):
        super().__init__(message)
        self.status = status
        self.payload = dict(code=code, error=message, **extra)


def stamp(path):
    try:
        info = path.stat()
        return info.st_mtime_ns, info.st_size
    except OSError:
        return None


@lru_cache(8)
def _config(path, version):
    if version is None:
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except (OSError, yaml.YAMLError, UnicodeError):
        raise ApiError(422,"data_invalid","请检查 V1 配置文件。") from None


def v1_config(root):
    cfg = _config(root/CONFIG, stamp(root/CONFIG))
    dirs = []
    for split in ("train","val"):
        path = (root/cfg.get("data",{}).get(split+"_dir", "data/dataset/"+split)).resolve()
        if not path.is_relative_to(root):
            raise ApiError(403,"forbidden_path","数据目录超出项目范围。")
        dirs.append(path)
    return cfg, dirs


def fashion_files(root):
    for base in ("labs/_lab_data","_lab_data"):
        folder = root/base/"FashionMNIST/raw"
        files = [folder/name if (folder/name).is_file() else folder/(name+".gz") for name in IDX]
        if all(f.is_file() for f in files):
            return files
    return []


@lru_cache(8)
def _paths(root, config_version):
    paths = [root/f for f in FILES]
    try:
        paths.extend(v1_config(root)[1])
    except ApiError:
        pass
    return paths


def revision(root):
    paths = _paths(root, stamp(root/CONFIG))
    items = [(str(p.relative_to(root)),stamp(p)) for p in paths]
    for base in ("labs/_lab_data","_lab_data"):
        folder = root/base/"FashionMNIST/raw"
        if folder.is_dir():
            for name in IDX:
                info = stamp(folder/name)
                items.append((base,name,info or ("gz",stamp(folder/(name+".gz")))))
    if (root/CIFAR).is_dir():
        for name in ("", "batches.meta","test_batch",*(f"data_batch_{i}" for i in range(1,6))):
            items.append((name,stamp(root/CIFAR/name)))
    for folder in paths[len(FILES):]:
        if folder.is_dir():
            items.extend((name,stamp(folder/name)) for name in STAGES[2]["classes"])
    return sha256(repr(items).encode()).hexdigest()[:12]


def check_revision(root, requested):
    current = revision(root)
    if requested is not None and current != requested:
        raise ApiError(409,"revision_stale","文件已变化，请重新同步进度。",current_revision=current)
    return current


def _merge(states):
    active = set(states) - {"ready"}
    if not active:
        return "ready"
    return next(iter(active)) if len(active)==1 else "in_progress"


def data_status(root):
    fashion = bool(fashion_files(root))
    cifar = (root/CIFAR).is_dir()
    _, folders = v1_config(root)
    counts = [sum(1 for name in STAGES[2]["classes"] for p in (folder/name).glob("*")
                  if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".webp"} and p.is_file()) for folder in folders]
    game = all(counts)
    return {
        "lab02":dict(mode="real",available=fashion,batches=94,
                     note="本地 Fashion-MNIST（6000 训练 / 1000 验证）" if fashion else "请补齐本地 Fashion-MNIST 文件。"),
        "lab03":dict(mode="real" if cifar else "synthetic",available=cifar,batches=125,
                     note="本地 CIFAR-10" if cifar else "示意图形，非真实 CIFAR-10 照片"),
        "v1":dict(mode="real" if game else "synthetic",available=game,batches=(counts[0]+63)//64 if game else None,
                  note="本地判定窗切片" if game else "尚未采集完整数据，当前使用合成示意切片"),
    }


def get_progress(project_root):
    root = Path(project_root).resolve()
    rev = revision(root)
    scan = scan_progress(root)
    tasks = scan["node_status"]
    def status(node):
        return _merge(tasks[t]["status"] for t in node["progress_ids"])

    slots, summary, capsules = {}, {}, {}
    focus = last = next_task = None
    for stage in STAGES:
        key = stage["id"]
        slots[key] = {k:status(n) for k,n in stage["bindings"].items()}
        states = [tasks[t]["status"] for t in stage["task_ids"] if tasks[t]["status"]!="ready"]
        done, total = states.count("completed"), len(states)
        summary[key] = dict(done=done,total=total,status=_merge(states),label=f"{stage['short_label']} · {done}/{total}")
        if "in_progress" in states and not focus:
            focus = key
        if done:
            last = key
        if not next_task:
            slot = next((s for s,v in slots[key].items() if v in ("upcoming","in_progress")),None)
            # §00 R-2 指定 Lab03 入门先看仓库提供的增强，不把它计作学习任务。
            if key=="lab03" and slot=="forward" and _merge(states)=="upcoming":
                slot = "transform"
            if slot:
                next_task = dict(stage=key,slot=slot)
    for capsule in COURSE["capsules"]:
        nodes = {n["node_id"]:status(n) for t in capsule["tracks"] for n in t["nodes"]}
        capsules[capsule["id"]] = dict(nodes=nodes, overall=_merge(nodes.values()))
    warning = tasks["dataloader_batch"]["note"]
    return dict(schema_version=3,revision=rev,scanned_at=datetime.now(timezone.utc).isoformat(),
                tasks=tasks,slot_status=slots,stage_summary=summary,capsule_status=capsules,
                data_status=data_status(root),warnings={"lab02.batch":warning if "shuffle=True" in warning else None},
                focus=dict(stage=focus or last or "lab02",slot="raw"),next_task=next_task,
                residual_placeholders=scan["residual_placeholders"])


def get_snippet(root, ref, requested=None):
    rev = check_revision(root, requested)
    if ref not in SNIPPET_REGISTRY:
        raise ApiError(404,"not_found","没有注册这个代码片段。")
    file, symbol, cell = SNIPPET_REGISTRY[ref]
    path = (root/file).resolve()
    if not path.is_relative_to(root/file.split("/")[0]):
        raise ApiError(403,"forbidden_path","代码文件超出允许的目录。")
    try:
        source = path.read_text(encoding="utf-8-sig")
        start = 1
        if cell:
            cells = json.loads(source)["cells"]
            for number, item in reversed(list(enumerate(cells,1))):
                if item.get("cell_type") != "code":
                    continue
                code = "".join(item["source"])
                try:
                    tree = ast.parse(code)
                except SyntaxError:
                    if number == cell:
                        source = code
                        break
                    continue
                if _symbol(tree,symbol) or symbol in _values(tree.body):
                    source, cell = code, number
                    break
            else:
                raise ValueError
        else:
            tree = ast.parse(source)
            node = _symbol(tree,symbol)
            if node is None:
                raise ValueError
            start = min([node.lineno]+[d.lineno for d in node.decorator_list])
            end = _symbol(tree,"build_eval_transform").end_lineno if file.endswith("/transforms.py") else node.end_lineno
            if symbol=="run_training":
                loader = next(n for n in ast.walk(node) if isinstance(n,ast.Assign) and
                              any(isinstance(t,ast.Name) and t.id=="train_loader" for t in n.targets))
                start,end = loader.lineno,loader.end_lineno
            source = "\n".join(source.splitlines()[start-1:end])
    except (OSError,ValueError,KeyError,TypeError,AttributeError,SyntaxError,StopIteration):
        raise ApiError(404,"not_found","未能读取指定代码片段。") from None
    lines = source.splitlines()
    try:
        stubs = prune_unreachable(ast.parse(source if cell else dedent(source)))
    except SyntaxError:
        stubs = []
    check_revision(root,rev)
    return dict(schema_version=3,ref=ref,revision=rev,file=file,symbol=symbol,cell=cell,
                kind="notebook_cell" if cell else "python_symbol",start_line=start,end_line=start+len(lines)-1,
                todo_lines=[i for i,l in enumerate(lines,1) if "TODO" in l or "NotImplementedError" in l],
                content=source,has_unreachable_stub=bool(stubs))

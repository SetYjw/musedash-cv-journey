"""保存后的学习进度、文件版本与数据状态。"""

from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import yaml

from .course import LAB01, LAB02, LAB03, STAGES
from .scanner import scan_progress
from .sources import FILES as DOCUMENTS, V1_FILES, checked

CONFIG = "configs/v1_train.yaml"
IDX = tuple(f"{split}-{name}-ubyte" for split in ("train","t10k") for name in ("images-idx3","labels-idx1"))
CIFAR = "labs/_lab_data/cifar-10-batches-py"
FILES = sorted({file for docs in DOCUMENTS.values() for file in docs.values()} |
               {"src/" + path for path in V1_FILES.values()} |
               {CONFIG, LAB01, LAB02, LAB03, "src/interfaces.py"} |
               {"solutions/" + file.removesuffix(".ipynb") + "_solution.ipynb" for file in (LAB01, LAB02, LAB03)})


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
    cfg = _config(checked(root, CONFIG), stamp(root/CONFIG))
    dirs = []
    for split in ("train","val"):
        path = (root/cfg.get("data",{}).get(split+"_dir", "data/dataset/"+split)).resolve()
        if not path.is_relative_to(root):
            raise ApiError(403,"forbidden_path","数据目录超出项目范围。")
        dirs.append(path)
    return cfg, dirs


def data_base(root, base):
    # 只接受本仓库主工作树共享的只读数据联接，子目录仍逐项校验。
    path = root / base
    resolved = path.resolve()
    if resolved != path:
        git = root / ".git"
        if git.is_file() and not git.is_symlink():
            gitdir = Path(git.read_text("utf8").strip().removeprefix("gitdir: "))
            if gitdir.parent.name == "worktrees" and resolved == gitdir.parents[2] / base:
                return resolved
        raise ApiError(403, "forbidden_path", "数据目录超出项目范围。")
    return path


def fashion_files(root):
    for base in ("labs/_lab_data","_lab_data"):
        folder = checked(data_base(root, base), "FashionMNIST/raw")
        files = [folder/name if (folder/name).is_file() else folder/(name+".gz") for name in IDX]
        if all(f.is_file() for f in files):
            return [checked(folder, f.name) for f in files]
    return []


def revision(root):
    paths = [checked(root, file) for file in FILES]
    paths.extend(v1_config(root)[1])
    items = [(str(p.relative_to(root)),stamp(p)) for p in paths]
    for base in ("labs/_lab_data", "_lab_data"):
        folder = checked(data_base(root, base), "FashionMNIST/raw")
        items.append((base, stamp(folder)))
        for name in IDX:
            for suffix in ("", ".gz"):
                items.append(stamp(checked(folder, name + suffix)))
    folder = checked(data_base(root, "labs/_lab_data"), "cifar-10-batches-py")
    for name in ("", "batches.meta","test_batch",*(f"data_batch_{i}" for i in range(1,6))):
        items.append(stamp(checked(folder, name)))
    for folder in paths[len(FILES):]:
        for name in STAGES[2]["classes"]:
            items.append(stamp(checked(folder, name)))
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
                  if checked(folder, p.relative_to(folder)).suffix.lower() in {".png",".jpg",".jpeg",".bmp",".webp"} and p.is_file()) for folder in folders]
    game = all(counts)
    return {
        "lab02":dict(mode="real",available=fashion,batches=94,last_batch_size=48,
                     note="本地 Fashion-MNIST（6000 训练 / 1000 验证）" if fashion else "请补齐本地 Fashion-MNIST 文件。"),
        "lab03":dict(mode="real" if cifar else "synthetic",available=cifar,batches=125,last_batch_size=64,
                     note="本地 CIFAR-10" if cifar else "用模拟图片看形状（未找到本地 CIFAR-10）"),
        "v1":dict(mode="real" if game else "synthetic",available=game,batches=(counts[0]+63)//64 if game else None,
                  last_batch_size=(counts[0] % 64 or 64) if game else None,
                  note="本地判定窗切片" if game else "用模拟图片看形状（尚未采集完整的实机切片）"),
    }


def get_progress(project_root):
    root = Path(project_root).resolve()
    rev = revision(root)
    scan = scan_progress(root)
    tasks = scan["node_status"]
    def status(node):
        return _merge(tasks[t]["status"] for t in node["progress_ids"])

    steps, summary = {}, {}
    focus = last = next_task = None
    for stage in STAGES:
        key = stage["id"]
        steps[key] = {st["id"]: status(st) for st in stage["steps"]}
        ids = {task for st in stage["steps"] for task in st["progress_ids"]}
        states = [tasks[t]["status"] for t in ids if tasks[t]["status"] != "ready"]
        done, total = states.count("completed"), len(states)
        summary[key] = dict(done=done, total=total, status=_merge(states),
                            label=f"{stage['short_label']} · {done}/{total}")
        if "in_progress" in states and not focus:
            focus = key
        if done:
            last = key
        if next_task is None and done < total:
            st = next(st for st in stage["steps"] if status(st) in ("upcoming", "in_progress"))
            sub = st["default_substep"]
            label = st["short"]
            if key == "lab03" and _merge(states) == "upcoming":
                st = stage["steps"][0]
                sub, label = "transform", "图像变换"
            next_task = dict(stage=key, step=st["id"], substep=sub,
                             label=f"继续 {stage['short_label']} · {label}")
    warning = tasks["dataloader_batch"]["note"]
    return dict(schema_version=4, revision=rev, scanned_at=datetime.now(timezone.utc).isoformat(),
                tasks=tasks, step_status=steps, stage_summary=summary, data_status=data_status(root),
                warnings={"lab02.prep": warning if "shuffle=True" in warning else None},
                focus=dict(stage=focus or last or "lab02", step="prep", substep="raw"), next_task=next_task)

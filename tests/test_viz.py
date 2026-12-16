"""V4 课程、静态源码、单批计算与本地服务契约。"""

import ast
import gzip
import json
import re
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest
import torch

from src.viz.course import COURSE, LAB02
from src.viz.progress import ApiError, get_progress, revision
from src.viz.prober import run_probe
from src.viz.server import create_server, _STATIC_FILES
from src.viz.sources import get_code
from src.viz.tracer import trace

ROOT = Path(__file__).resolve().parents[1]
REQUEST = {"stage":"lab02","pick":{"by":"class","value":9},"seed":42}


def test_course():
    assert COURSE["schema_version"] == 4 and "revision" not in COURSE
    assert {r["symbol"] for r in COURSE["dim_roles"].values() if r["semantic_color"]} == set("BCHWK")
    for stage in COURSE["stages"]:
        sid = stage["id"]
        docs = {d["id"]: get_code(ROOT, sid, d["id"]) for d in stage["documents"]}
        cards = stage["symbols"]
        assert set(cards) == {o["symbol"] for doc in docs.values() for o in doc["occurrences"]}
        assert [s["id"] for s in stage["steps"]] == ["prep","model","train","eval","record"]
        for step in stage["steps"]:
            assert step["default_substep"] in {s["id"] for s in step["substeps"]}
            for sub in step["substeps"]:
                doc = docs[sub["doc"]]
                assert sub["anchor"] in doc["anchors"]
                assert 2 <= len(sub["key_symbols"]) <= 4
                assert set(sub["key_symbols"]) <= cards.keys()
                assert len(sub["question"]) <= 22 and len(sub["summary"]) <= 50
                ex = sub["exercise"]
                assert ex["checks"] and ex["prompt"] and set(ex["mask_anchors"]) <= doc["mask_ranges"].keys()
        for key, card in cards.items():
            assert key == card["id"] and 0 < len(card["what"]) <= 40
            assert card["defined_anchor"] in docs[card["doc"]]["anchors"]
            assert not card["api_ref"] or card["api_ref"] in COURSE["apis"]
            for link in card["from_links"] + card["to_links"]:
                assert link["anchor"] in docs[cards[link["symbol"]]["doc"]]["anchors"]
                assert len(link.get("why","")) <= 18
            for arg in card["call_args"]:
                assert not arg["symbol"] or arg["symbol"] in cards
        for entry in [*cards.values(), *COURSE["apis"].values()]:
            assert all(len(p["wrong"] + p["why"]) <= 60 for p in entry["pitfalls"])


def test_autograd():
    fit, demo = run_probe("lab01_autograd", ROOT)["frames"]
    values = fit["values"]
    steps = values["steps"]
    assert [s["step"] for s in steps] == [0, 1, *range(5,201,5)]
    assert len(values["x"]) == len(values["y"]) == 128
    assert len(values["parabola_b0"]["loss_grid"]) == 41
    assert [steps[0][k] for k in ("w","b","loss","w_grad","b_grad")] == pytest.approx([0,0,18.0306,-9.4803,2.4],abs=.0001)
    assert [steps[1][k] for k in ("w","b","loss")] == pytest.approx([.474,-.12,13.5674],abs=.0001)
    assert steps[-1]["loss"] < .02 * steps[0]["loss"]
    assert demo["values"] == dict(first_grad=3, without_clear=6, with_clear=3, added_grad=3,
                                  factor=3, demo_value=1, demo_value_after=1)


def test_numeric_single_step():
    result = trace(ROOT,dict(REQUEST, revision=revision(ROOT)))
    steps = result["steps"]
    batch,pos = steps["batch"],result["sample"]["selected_pos"]
    indices = batch["indices"]
    assert len(set(indices))==64 and indices[pos]==result["sample"]["index"]
    folder = ROOT/"labs/_lab_data/FashionMNIST/raw"
    def read(name,header,count):
        with (folder/("train-"+name+"-ubyte")).open("rb") as stream:
            stream.seek(header)
            return torch.frombuffer(bytearray(stream.read(count)),dtype=torch.uint8)
    pixels = read("images-idx3",16,6000*784).reshape(6000,1,28,28)[indices]
    y = read("labels-idx1",8,6000).long()[indices]
    x = (pixels.float()/255-.5)/.5
    assert x.min()==-1 and x.max()==1 and y[pos]==9
    assert pixels[pos].flatten().tolist()==steps["raw"]["matrix"]
    def compare(actual,expected):
        torch.testing.assert_close(torch.as_tensor(actual),torch.as_tensor(expected),atol=1e-6,rtol=1e-5)
    compare(steps["transform"]["normalized"]["matrix"],x[pos].flatten())
    with torch.random.fork_rng(devices=[]):
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(43)
            nn = torch.nn
            model = nn.Sequential(nn.Flatten(),nn.Linear(784,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,10))
            optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
            before = [p.detach().clone() for p in model.parameters()]
            torch.random.default_generator.manual_seed(44)
            hidden = model[:3](x)
            logits = model[3:](hidden)
            loss = nn.CrossEntropyLoss()(logits,y)
            loss.backward()
            compare(steps["logits"]["values"],logits[pos].detach())
            compare(steps["loss"]["sample_loss"],-logits[pos].log_softmax(0)[9].item())
            compare(steps["loss"]["batch_loss"],loss.item())
            assert 1.6 <= loss.item() <= 3.0
            unit = int(hidden[pos].argmax())
            compare(steps["backward"]["first_layer_grad"]["values"],model[1].weight.grad[unit])
            optimizer.step()
            for p,old,g,d in zip(model.parameters(),before,steps["backward"]["layer_grads"],
                                 steps["step"]["layer_deltas"],strict=True):
                compare(g["l2_norm"],p.grad.norm())
                compare(d["delta_l2"],(p.detach()-old).norm())
            torch.random.default_generator.manual_seed(44)
            compare(steps["step"]["loss_after"],nn.CrossEntropyLoss()(model(x),y).item())
            assert steps["step"]["total_delta_norm"]>0
            assert steps["evaluate"]["params_unchanged"] and steps["evaluate"]["buffers_unchanged"]
        finally:
            torch.set_num_threads(previous)




@pytest.fixture
def project(tmp_path):
    from src.viz.progress import FILES
    for file in FILES:
        if (ROOT/file).is_file():
            (tmp_path/file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/file, tmp_path/file)
    folder = tmp_path/"labs/_lab_data/FashionMNIST/raw"
    folder.mkdir(parents=True)
    for split, count in (("train",6000),("t10k",1000)):
        (folder/f"{split}-images-idx3-ubyte").write_bytes(struct.pack(">4I",2051,count,28,28)+bytes(range(196))*4*count)
        (folder/f"{split}-labels-idx1-ubyte").write_bytes(struct.pack(">2I",2049,count)+bytes(range(10))*(count//10))
    return tmp_path


def test_smoke_examples(project):
    from src.viz.tracer import reference_module
    from torchvision import datasets
    import numpy as np
    from PIL import Image

    class TinyCifar:
        def __init__(self, root, train, download, transform):
            assert not download and root == project/"labs/_lab_data"
            self.transform = transform

        def __getitem__(self, index):
            return self.transform(Image.fromarray(np.full((32,32,3),index,dtype=np.uint8))), index % 10

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with patch.object(datasets, "CIFAR10", TinyCifar), patch("torch.cuda.is_available", return_value=False):
            for stage in ("lab02", "lab03"):
                lab = reference_module(project, stage, "main")
                cls = lab.SimpleMLP if stage == "lab02" else lab.MiniCIFARCNN
                batches, snapshots = [], []

                def inspect(model, args, output):
                    batches.append((model.training, len(output)))
                    snapshots.append(next(model.parameters()).detach().clone())
                    if not model.training:
                        assert torch.is_inference_mode_enabled()

                model = cls()
                with model.register_forward_hook(inspect), patch.object(lab, cls.__name__, return_value=model):
                    history = lab.main(["--smoke"])
                assert batches == [(True,64),(True,48),(False,32)]
                assert not torch.equal(snapshots[0], snapshots[1])
                assert torch.equal(snapshots[2], next(model.parameters()))
                if stage == "lab02":
                    assert set(history) == {"tr_loss","val_loss","val_acc"}
                    assert all(len(v)==1 for v in history.values())
    finally:
        torch.set_num_threads(threads)


def test_idx(project):
    def read():
        return trace(project, dict(REQUEST, revision=revision(project)))
    baseline = read()
    folder = project/"labs/_lab_data/FashionMNIST/raw"
    for path in list(folder.iterdir()):
        path.with_suffix(".gz").write_bytes(gzip.compress(path.read_bytes()))
        path.unlink()
    assert read()["steps"] == baseline["steps"]
    path = folder/"train-labels-idx1-ubyte.gz"
    data = gzip.decompress(path.read_bytes())
    for content in (b"0000"+data[4:],data[:-1],data[:-1]+bytes([10]),None):
        if content:
            path.write_bytes(gzip.compress(content))
        else:
            path.unlink()
        with pytest.raises(ApiError) as error:
            read()
        assert error.value.status == 422
        assert error.value.payload["code"] == ("data_invalid" if content else "data_missing")


def test_scopes_and_progress(project):
    path = project/LAB02
    nb = json.loads((ROOT/"solutions"/LAB02.replace(".ipynb","_solution.ipynb")).read_text("utf8"))
    train = next(c for c in nb["cells"] if "def train_one_epoch" in "".join(c["source"]))
    src = "".join(train["source"]).replace("images","x").replace("labels","y")
    src = src.replace("loss = criterion", 'note = "中文🍎"; loss = criterion')
    train["source"] = src.replace("return total_loss / total, correct / total",
                                  "return total_loss / total, correct / total\n    raise NotImplementedError")
    nb["cells"].insert(0, {"cell_type":"code", "source":"a = 1"})
    path.write_text(json.dumps(nb),"utf8")
    progress = get_progress(project)
    assert len(progress["tasks"]) == 28 and progress["stage_summary"]["lab02"]["done"] == 6
    assert progress["data_status"]["lab02"]["last_batch_size"] == 48
    doc = get_code(project,"lab02","main","learner","loss")
    assert doc["status"] == "ok" and doc["cell"] == nb["cells"].index(train)+1
    assert doc["focus_anchor"] == "train.loss"
    seen = set()
    for o in doc["occurrences"]:
        line = doc["text"].splitlines()[o["line"]-1].encode("utf-16-le")
        word = line[o["col"]*2:o["end_col"]*2].decode("utf-16-le")
        if word in ("loss","x","y"):
            scope = "train" if o["line"] < doc["anchors"]["main.evaluate"]["line"] else "eval"
            assert o["symbol"] == scope+"."+{"loss":"loss","x":"images","y":"labels"}[word]
            seen.add(o["symbol"])
    assert len(seen) == 6
    old = progress["revision"]
    ambiguous = "def train_one_epoch(loader):\n    for x,y in loader: pass\n    for a,b in loader: pass"
    path.write_text(json.dumps({"cells":[{"cell_type":"code","source":ambiguous}]}), "utf8")
    assert get_code(project,"lab02","main","learner","loss")["status"] == "unmapped"
    nb["cells"].append({"cell_type":"code","source":"def train_one_epoch():\n    raise NotImplementedError"})
    path.write_text(json.dumps(nb),"utf8")
    assert get_code(project,"lab02","main","learner","loss")["status"] == "stub"
    with pytest.raises(ApiError) as err:
        get_code(project,"lab02","main",revision=old)
    assert err.value.status == 409
    path.write_text('{"cells":[]}',"utf8")
    empty = get_code(project,"lab02","main","learner","loss")
    assert empty["status"] == "unmapped" and empty["text"] == "" and not empty["occurrences"]
    assert not empty["anchors"] and empty["focus_anchor"] is None


def test_coverage_and_changes():
    from src.viz.sources import ENTRY
    import builtins
    for stage in COURSE["stages"]:
        docs = {d["id"]:get_code(ROOT,stage["id"],d["id"]) for d in stage["documents"]}
        for key, doc in docs.items():
            lines = doc["text"].splitlines()
            positions = set()
            for o in doc["occurrences"]:
                line = lines[o["line"]-1].encode("utf-16-le")
                token = line[o["col"]*2:o["end_col"]*2].decode("utf-16-le")
                assert token == stage["symbols"][o["symbol"]]["name"]
                positions.add((o["line"],token))
            for link in doc["cross_links"]:
                assert link["target_anchor"] in docs[link["target_doc"]]["anchors"]
            tree = ast.parse(doc["text"])
            for block in tree.body:
                if stage["id"] == "v1" and getattr(block,"name",None) not in ENTRY[key]:
                    continue
                for n in ast.walk(block):
                    if isinstance(n, ast.Name) and n.id != "_" and n.id not in vars(builtins):
                        assert (n.lineno,n.id) in positions
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                        assert (n.lineno,n.name) in positions
                    if isinstance(n, ast.arg):
                        assert (n.lineno,n.arg) in positions
                    if isinstance(n, ast.Call) and isinstance(n.func,ast.Attribute):
                        assert (n.func.end_lineno,n.func.attr) in positions
            if stage["id"] == "lab03":
                assert doc["anchors"]["main.ColorJitter"]["line"] in doc["changed_lines"]
                assert 1 not in doc["changed_lines"]
                assert doc["anchors"]["main.backward"]["line"] not in doc["changed_lines"]
            else:
                assert not doc["changed_lines"]
        if stage["id"] == "v1":
            assert len(docs["main"]["cross_links"]) == 9
            assert docs["main"]["focus_anchor"] == "main.run_training"


def test_probes():
    from src.controller.v1_rule_controller import V1RuleController, PerceptionResult, LanePrediction
    layout = run_probe("lab01_preprocess", ROOT)
    spot = layout["frames"][0]["values"]
    assert spot["matches"] and spot["rgb_in"] == [51,102,255] and spot["rgb_out"] == [.2,.4,1.]
    assert spot["spot_shape_out"] == [1,3,2,3] and len(layout["images"]) == 3
    live = run_probe("v1_live_perception", ROOT)
    lanes = live["frames"][0]["values"]
    assert lanes["batch_shape"] == [2,3,64,64] and not lanes["trained_weights"]
    assert [sum(p) for p in lanes["probs"]] == pytest.approx([1,1])
    assert all(im["data_url"].startswith("data:image/png;base64,") for im in live["images"])
    timeline = run_probe("v1_live_controller", ROOT)["frames"][0]["values"]
    control = V1RuleController(**timeline["config"])
    assert len(timeline["rows"]) == 7
    for row in timeline["rows"]:
        def prediction(label):
            i = lanes["classes"].index(label)
            return LanePrediction(i,label,.97,tuple(.97 if j==i else .01 for j in range(4)))
        inp = PerceptionResult(prediction(row["upper"]),prediction(row["lower"]))
        assert row["state_before"]["lower_holding"] == control._states["lower"].is_holding
        out = control.decide(inp, row["timestamp_ms"])
        assert row["actions"] == [dict(lane=a.lane, key=a.key, action=a.action, reason=a.reason) for a in out.actions]
        assert row["state_after"]["lower_miss"] == control._states["lower"].hold_miss_frames


BAD_COPY = re.compile("独立样例|学习者代码|参考实现运行中|悬停查看|残留占位行|降级|回退")


@pytest.fixture
def service(project):
    with create_server(project, port=0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(path, data=None, headers=(), status=200):
            conn = HTTPConnection(*server.server_address, timeout=30)
            body = data if isinstance(data,bytes) else json.dumps(data).encode()
            keys = dict(headers)
            conn.putrequest("GET" if data is None else "POST", path, skip_host="Host" in keys)
            for name, value in headers:
                conn.putheader(name, f"localhost:{server.server_port}" if value=="local" else value)
            if "Content-Length" not in keys:
                conn.putheader("Content-Length", str(len(body)))
            if "Content-Type" not in keys:
                conn.putheader("Content-Type","application/json")
            conn.endheaders(body if data is not None else None)
            response = conn.getresponse()
            raw = response.read().decode()
            conn.close()
            assert response.status == status, raw[:200]
            assert not any(k.lower().startswith("access-control-allow-") for k in response.headers)
            assert response.headers["Cache-Control"] == "no-store"
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            assert not BAD_COPY.search(raw)
            result = json.loads(raw)
            if status != 200:
                assert "code" in result and "error" in result
                assert "Traceback" not in raw and project.name not in raw
            return result

        try:
            yield request
        finally:
            server.shutdown()
            worker.join()


def test_http_and_sentinel(project, service):
    from src.viz.sources import V1_FILES
    from src.viz.prober import list_probe_ids
    marker = project/"executed"
    sentinel = f'from pathlib import Path\nPath({str(marker)!r}).touch()\nraise AssertionError("learner executed")\n'
    for path in (project/"labs").glob("*.ipynb"):
        nb = json.loads(path.read_text("utf8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                cell["source"] = sentinel + "".join(cell["source"])
        path.write_text(json.dumps(nb), "utf8")
    for file in V1_FILES.values():
        (project/"src"/file).write_text(sentinel,"utf8")
    course = service("/api/course")
    assert course == COURSE
    rev = service("/api/progress")["revision"]
    for stage in course["stages"] + course["capsules"]:
        for doc in stage["documents"]:
            url = f'/api/code?stage={stage["id"]}&doc={doc["id"]}'
            assert service(url)["text"]
            service(url + "&mode=learner")
    for stage in course["stages"]:
        sid = stage["id"]
        result = service("/api/trace", dict(REQUEST,stage=sid,revision=rev,pick=dict(by="index",value=0)))
        assert set(result) == {"schema_version","revision","stage","data_mode","seed","elapsed_ms","sample","steps","symbol_values"}
        assert result["data_mode"] == ("real" if sid=="lab02" else "synthetic")
        assert set(result["symbol_values"]) <= stage["symbols"].keys()
        assert set(result["steps"]) == set("raw dataset transform batch forward logits loss backward step evaluate".split())
        assert result["steps"]["evaluate"]["params_unchanged"]
        assert (result["steps"]["evaluate"]["val_loss"] is None) == (sid=="lab03")
    for name in list_probe_ids():
        result = service("/api/probe", dict(probe_id=name,revision=rev))
        assert set(result) == {"schema_version","revision","probe_id","frames","images"}
    assert not marker.exists()


def test_web_copy():
    web = ROOT/"src/viz/web"
    for file in web.rglob("*"):
        if not file.is_file() or file.suffix not in (".css",".js",".html"):
            continue
        # V3 文件在前端迁移期间仍可能留在磁盘，但不能再由服务提供。
        url = "/" + file.relative_to(web).as_posix()
        if url in ("/js/detail.js","/js/views/probe_view.js","/js/axis.js","/js/trace_bar.js"):
            assert url not in _STATIC_FILES
            continue
        text = file.read_text("utf8")
        assert not BAD_COPY.search(text)
        assert not re.search(r"\.innerHTML\s*[+]?=|https?://(?:cdn\.|unpkg\.|fonts\.)",text)


def test_security(service, project):
    with pytest.raises(ValueError):
        create_server(project,host="0.0.0.0",port=0)
    for path in ["/api/snippet", "/api/state","/js/../server.py","/js/detail.js","/js/views/probe_view.js"]:
        assert service(path,status=404)["code"] == "not_found"
    for path in ["/api/course?a=b","/api/progress?x=y","/api/code?stage=v1&doc=main&doc=model",
                 "/api/code?doc=main","/api/code?stage=v1&doc=main&file=x","/api/code?stage=v1&doc=bad"]:
        service(path,status=400)
    for doc in ("../file","%2Fsrc","C%3A%5Cdata","%2e%2e%5cfile"):
        service("/api/code?stage=v1&doc="+doc,status=403)
    rev = revision(project)
    body = dict(REQUEST,revision=rev)
    for payload in [dict(body,seed=True),dict(body,seed=2**31),dict(body,extra=0), [],REQUEST,
                    dict(body,pick={"by":"index","value":6000}),dict(body,pick={"by":"class","value":True}),
                    dict(body,pick={"by":"random","value":1}),dict(body,pick={"by":"index","value":-1})]:
        service("/api/trace",payload,status=400)
    for data in ({"probe_id":"lab01_autograd","mode":"auto"},{"probe_id":"bad"},{"probe_id":[]},
                 b'{"probe_id":NaN}',b'{"probe_id":Infinity}',b'{"probe_id":-Infinity}'):
        service("/api/probe",data,status=400)
    for headers, data, expected in [
        ([("Host","evil.test")], b"{}", 403), ([("Host","local"),("Host","local")], b"{}",403),
        ([("Origin","https://example.org")],b"{}",403), ([("Origin","x"),("Origin","y")],b"{}",403),
        ([("Transfer-Encoding","chunked")], b"{}",400), ([("Content-Type","text/plain")], b"{}",415),
        ([("Content-Type","application/json")]*2,b"{}",415), ([],b'{"a":1,"a":2}',400),
        ([],b"x"*16385,413), ([],b"\xff",400), ([("Content-Length","-2")],b"{}",400),
        ([("Content-Length","2"),("Content-Length","2")],b"{}",400)]:
        result = service("/api/trace",data,headers,expected)
        if data.startswith(b'{"a"'):
            assert result["code"] == "duplicate_key"
    for path, data in [("/api/code?stage=v1&doc=main&revision=old", None),
                       ("/api/probe",dict(probe_id="lab01_autograd",revision="old")),
                       ("/api/trace",dict(body,revision="old"))]:
        assert service(path,data,status=409)["current_revision"] == rev
    with patch("src.viz.server._COMPUTE_LOCK") as lock:
        lock.acquire.return_value = False
        assert service("/api/trace",body,status=503)["code"] == "busy"


def test_concurrent(project, service):
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    pair = [("/api/trace",dict(REQUEST,revision=revision(project))), ("/api/probe",{"probe_id":"lab01_autograd"})]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda args:service(*args),pair*2))
    assert results[:2] == results[2:]
    assert torch.equal(state,torch.get_rng_state()) and threads == torch.get_num_threads()


def test_symlink(project, service):
    path = project/"src/viz/examples/lab02.py"
    path.unlink()
    try:
        path.symlink_to(ROOT/"scripts/train.py")
    except OSError:
        # 未开启 Windows 开发者模式时，模拟解析后的越界目标。
        resolve = Path.resolve
        with patch.object(Path,"resolve",lambda self: ROOT/"scripts/train.py" if self==path else resolve(self)):
            service("/api/code?stage=lab02&doc=main",status=403)
    else:
        service("/api/code?stage=lab02&doc=main",status=403)


@pytest.mark.parametrize("stage", ["lab03", "v1"])
def test_cnn_reference_step(project, stage):
    from src.viz import tracer
    from src.viz.examples.lab03 import MiniCIFARCNN
    from solutions.models.simple_cnn import SimpleMuseDashCNN
    from solutions.data.dataset import compute_class_weights

    captured = {}
    original = tracer._data

    def capture(*args):
        result = original(*args)
        captured["batch"] = result[3][0]
        captured["counts"] = result[4]
        captured["rng"] = torch.get_rng_state()
        return result

    with patch.object(tracer, "_data", capture):
        result = trace(project, dict(stage=stage, revision=revision(project), pick=dict(by="index",value=3), seed=42))
    assert result["data_mode"] == "synthetic"
    x,y = captured["batch"]
    steps = result["steps"]
    pos = result["sample"]["selected_pos"]
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(43)
            model = MiniCIFARCNN() if stage=="lab03" else SimpleMuseDashCNN()
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
            weights = compute_class_weights(captured["counts"],power=.5) if stage=="v1" else None
            criterion = torch.nn.CrossEntropyLoss(weight=weights)
            torch.set_rng_state(captured["rng"])
            logits = model(x)
            loss = criterion(logits,y)
            loss.backward()
            if stage == "v1":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            assert logits[pos].tolist() == pytest.approx(steps["logits"]["values"], abs=1e-6)
            assert loss.item() == pytest.approx(steps["loss"]["batch_loss"], abs=1e-6)
            torch.set_rng_state(captured["rng"])
            assert criterion(model(x), y).item() == pytest.approx(steps["step"]["loss_after"], abs=1e-6)
    finally:
        torch.set_num_threads(threads)


def test_focus_and_revision(project):
    from src.viz.progress import FILES
    from src.viz.scanner import scan_progress
    scan = scan_progress(project)
    tasks = scan["node_status"]
    for task in tasks.values():
        if task["status"] != "ready":
            task["status"] = "upcoming"
    with patch("src.viz.progress.scan_progress", return_value=scan):
        assert get_progress(project)["focus"] == dict(stage="lab02", step="prep", substep="raw")
        for step in COURSE["stages"][0]["steps"]:
            for task in step["progress_ids"]:
                tasks[task]["status"] = "completed"
        assert get_progress(project)["next_task"] == dict(stage="lab03",step="prep",substep="transform",
                                                         label="继续 Lab 03 · 图像变换")
        tasks["conv_stage1"]["status"] = "in_progress"
        assert get_progress(project)["focus"]["stage"] == "lab03"
        for task in tasks.values():
            if task["status"] != "ready":
                task["status"] = "completed"
        assert get_progress(project)["focus"]["stage"] == "v1"
        assert get_progress(project)["next_task"] is None
    for file in FILES:
        path = project/file
        assert path.is_file()
        previous = revision(project)
        with path.open("ab") as stream:
            stream.write(b"\n")
        assert revision(project) != previous

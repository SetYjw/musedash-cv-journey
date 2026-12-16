"""Check the catalog, live repository progress, probes, and local HTTP API."""

import torch
import pytest
from unittest.mock import patch
import sys
from src.viz.tracer import trace
from src.viz.progress import ApiError,revision
import time
import gzip
import shutil
import struct
from http.client import HTTPConnection
from concurrent.futures import ThreadPoolExecutor
import base64
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.viz.course import LAB02, TASKS, SNIPPET_REGISTRY, COURSE
from src.viz.progress import get_progress
from src.viz.prober import list_probe_ids, run_probe
from src.viz.scanner import scan_progress
from src.viz.server import create_server


ROOT = Path(__file__).resolve().parents[1]
SOLUTION_LAB02 = SNIPPET_REGISTRY["sol.lab02.mlp"][0]
TRANSFORMS_STUB = '''IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(image_size, aug_cfg):
    raise NotImplementedError("TODO(Learner): 请完成 build_train_transform()")


def build_eval_transform(image_size):
    raise NotImplementedError("TODO(Learner): 请完成 build_eval_transform()")
'''
STAGE_IDS = [
    "stage1_lab01",
    "stage2_lab02",
    "stage3_lab03",
    "stage4_v1_train",
    "stage5_v1_live",
]
PROBE_IDS = {
    "lab01_preprocess", "lab01_autograd",
    "lab02_dataloader", "lab02_mlp",
    "lab03_cnn_stages", "lab03_feature_maps",
    "v1_dataset_weights", "v1_transforms", "v1_cnn_forward", "v1_train_step",
    "v1_live_perception", "v1_live_controller",
}
STATUSES = {"completed", "in_progress", "upcoming", "ready"}
PROBE_FIELDS = {
    "ok", "probe_id", "source_used", "learner_not_implemented", "message",
    "error", "tensors", "images", "bars", "details",
}


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.progress = scan_progress(ROOT)
        cls.nodes = [{"id": t, "stage_id": k} for k, ts in TASKS.items() for t in ts]

    def test_progress_contract_covers_catalog(self):
        progress = self.progress
        self.assertEqual(set(progress["node_status"]), {node["id"] for node in self.nodes})
        self.assertEqual(set(progress["stage_summary"]), set(STAGE_IDS))
        for snapshot in progress["node_status"].values():
            self.assertIn(snapshot["status"], STATUSES)
            self.assertIsInstance(snapshot["note"], str)
        for summary in progress["stage_summary"].values():
            self.assertIn(summary["status"], STATUSES)
            self.assertIsInstance(summary["note"], str)
            self.assertIs(type(summary["completed"]), int)
            self.assertIs(type(summary["total"]), int)
            self.assertGreater(summary["total"], 0)
            self.assertLessEqual(0, summary["completed"])
            self.assertLessEqual(summary["completed"], summary["total"])
        overall = progress["overall"]
        for key in ("completed", "total", "percent"):
            self.assertIs(type(overall[key]), int)
        self.assertLessEqual(0, overall["completed"])
        self.assertLessEqual(overall["completed"], overall["total"])
        self.assertIn(overall["percent"], range(101))

    def test_scanner_tracks_lab02_training_and_evaluation_independently(self):
        completed_train = (
            "def train_one_epoch(model, loader, criterion, optimizer, device):\n"
            "    model.train()\n"
            "    for x, y in loader:\n"
            "        optimizer.zero_grad()\n"
            "        loss = criterion(model(x.to(device)), y.to(device))\n"
            "        loss.backward()\n"
            "        optimizer.step()\n"
        )
        completed_eval = (
            "@torch.inference_mode()\n"
            "def evaluate(model, loader, criterion, device):\n"
            "    model.eval()\n"
            "    return sum(criterion(model(x.to(device)), y.to(device)).item() for x, y in loader)\n"
        )
        train_stub = "def train_one_epoch(*args):\n    raise NotImplementedError\n"
        eval_stub = "def evaluate(*args):\n    raise NotImplementedError\n"
        train_return_none = "def train_one_epoch(*args):\n    return None\n"
        eval_only_mode = "def evaluate(model, loader, criterion, device):\n    model.eval()\n"
        with TemporaryDirectory() as directory:
            notebook = Path(directory) / LAB02
            notebook.parent.mkdir()
            for train, evaluate, expected in (
                (completed_train, eval_stub, ("completed", "upcoming")),
                (train_stub, completed_eval, ("upcoming", "completed")),
                (completed_train, completed_eval, ("completed", "completed")),
                (completed_train, "", ("completed", "upcoming")),
                (train_return_none, eval_only_mode, ("upcoming", "in_progress")),
            ):
                with self.subTest(expected=expected):
                    notebook.write_text(json.dumps({"cells": [
                        {"cell_type": "code", "source": train.splitlines(keepends=True)},
                        {"cell_type": "code", "source": evaluate},
                    ]}), encoding="utf-8")
                    progress = scan_progress(directory)
                    entries = progress["node_status"]
                    self.assertEqual((entries["train_loop"]["status"], entries["eval_loop"]["status"]), expected)
                    self.assertNotIn("train_eval_loop", entries)
                    self.assertEqual(progress["stage_summary"]["stage2_lab02"]["total"], 6)

    def test_scanner_detects_validation_shuffle_and_fix(self):
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # 用参考答案 notebook 作夹具，避免依赖学习者当前的作业内容。
            lab02_path = tmp_root / LAB02
            lab02_path.parent.mkdir(parents=True)
            shutil.copy2(ROOT / SOLUTION_LAB02, lab02_path)
            raw = lab02_path.read_text(encoding="utf-8")

            # 1. 验证 val_loader 为 shuffle=True 时会精确提示 in_progress
            with_true = raw.replace("shuffle=False)", "shuffle=True)")
            if "val_loader = DataLoader(val_ds,batch_size=64,shuffle=False)" in raw:
                with_true = raw.replace(
                    "val_loader = DataLoader(val_ds,batch_size=64,shuffle=False)",
                    "val_loader = DataLoader(val_ds,batch_size=64,shuffle=True)",
                )
            lab02_path.write_text(with_true, encoding="utf-8")
            prog_true = scan_progress(tmp_root)
            self.assertIn("shuffle=True", get_progress(tmp_root)["warnings"]["lab02.batch"])
            loader_true = prog_true["node_status"]["dataloader_batch"]
            self.assertEqual(loader_true["status"], "in_progress")
            self.assertIn("val_loader", loader_true["note"])
            self.assertIn("shuffle=True", "".join(loader_true["note"].split()))

            # 2. 验证改为 shuffle=False 并保存后，立刻变为 completed 且不再报警
            with_false = with_true.replace(
                "val_loader = DataLoader(val_ds,batch_size=64,shuffle=True)",
                "val_loader = DataLoader(val_ds,batch_size=64,shuffle=False)",
            ).replace(
                "val_loader = DataLoader(val_ds, batch_size=64, shuffle=True)",
                "val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)",
            )
            lab02_path.write_text(with_false, encoding="utf-8")
            prog_false = scan_progress(tmp_root)
            loader_false = prog_false["node_status"]["dataloader_batch"]
            self.assertEqual(loader_false["status"], "completed")

        # 3. 核对基础设施 stage5 在真实仓库中始终就绪
        status = self.progress["node_status"]
        for node in self.nodes:
            if node["stage_id"] == "stage5_v1_live":
                self.assertEqual(status[node["id"]]["status"], "ready", node["id"])


class ProbeAssertions:
    def assert_probe_payload(self, result, probe_id):
        self.assertTrue(PROBE_FIELDS <= result.keys())
        self.assertEqual(result["probe_id"], probe_id)
        self.assertIs(type(result["ok"]), bool)
        self.assertIs(type(result["learner_not_implemented"]), bool)
        self.assertIn(result["source_used"], {"learner", "solution", "builtin"})
        self.assertIsInstance(result["message"], str)
        self.assertIsInstance(result["error"], str)
        self.assertIsInstance(result["details"], dict)
        for key in ("tensors", "images", "bars"):
            self.assertIsInstance(result[key], list)

        for tensor in result["tensors"]:
            for key in ("name", "shape", "dtype"):
                self.assertIsInstance(tensor[key], str)
                self.assertTrue(tensor[key])
            for key in ("min", "max", "mean"):
                self.assertIsInstance(tensor[key], (int, float))
                self.assertTrue(math.isfinite(tensor[key]))
            self.assertLessEqual(tensor["min"], tensor["max"])

        for image in result["images"]:
            self.assertIsInstance(image["label"], str)
            header, encoded = image["data_url"].split(",", 1)
            self.assertEqual(header, "data:image/png;base64")
            png = base64.b64decode(encoded, validate=True)
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(png[12:16], b"IHDR")
            self.assertGreater(int.from_bytes(png[16:20], "big"), 0)
            self.assertGreater(int.from_bytes(png[20:24], "big"), 0)
            self.assertEqual(png[-8:-4], b"IEND")

        for bar in result["bars"]:
            self.assertIsInstance(bar["label"], str)
            self.assertIsInstance(bar["value"], (int, float))
            self.assertTrue(math.isfinite(bar["value"]))
            self.assertIsInstance(bar["display"], str)

    def assert_learner_todo(self, result, probe_id):
        self.assert_probe_payload(result, probe_id)
        self.assertFalse(result["ok"])
        self.assertTrue(result["learner_not_implemented"])
        self.assertEqual(result["source_used"], "learner")
        self.assertRegex(result["error"], r"[\u4e00-\u9fff]")


class ProbeTests(ProbeAssertions, unittest.TestCase):
    def test_learner_and_auto_report_unimplemented_transforms(self):
        # 用固定的 TODO 桩代替学习者文件：学习者写完 transforms 后本测试也不应失败。
        with TemporaryDirectory() as directory:
            stub = Path(directory) / "src/data/transforms.py"
            stub.parent.mkdir(parents=True)
            stub.write_text(TRANSFORMS_STUB, encoding="utf-8")
            for mode in ("learner", "auto"):
                with self.subTest(mode=mode):
                    result = run_probe("v1_transforms", mode, directory)
                    self.assert_learner_todo(result, "v1_transforms")

    def test_every_solution_probe_runs_and_each_stage_has_visual_results(self):
        snapshots = {}
        for probe_id in sorted(PROBE_IDS):
            with self.subTest(probe_id=probe_id):
                result = run_probe(probe_id, "solution", ROOT)
                self.assert_probe_payload(result, probe_id)
                self.assertTrue(result["ok"], result["error"] or result["message"])
                self.assertFalse(result["learner_not_implemented"])
                self.assertIn(result["source_used"], {"solution", "builtin"})
                self.assertTrue(any(result[key] for key in ("tensors", "images", "bars", "details")))
                snapshots[probe_id] = result

        self.assertEqual(set(list_probe_ids()), PROBE_IDS)
        for prefix in ("lab01", "lab02", "lab03", "v1_live", "v1_"):
            stage = [v for k,v in snapshots.items() if k.startswith(prefix)]
            self.assertTrue(any(v["tensors"] for v in stage))
            self.assertTrue(any(v["images"] for v in stage))

        for probe_id, expected in {
            "lab01_preprocess": {
                "raw_nhwc": ("(2, 96, 96, 3)", "uint8"),
                "preprocessed_nchw": ("(2, 3, 96, 96)", "float32"),
            },
            "lab02_dataloader": {"images": ("(64, 1, 28, 28)", "float32"), "labels": ("(64,)", "int64")},
            "lab03_cnn_stages": {
                "input": ("(1, 3, 32, 32)", "float32"), "stage1": ("(1, 32, 16, 16)", "float32"),
                "stage2": ("(1, 64, 8, 8)", "float32"), "stage3": ("(1, 128, 4, 4)", "float32"),
                "pooled": ("(1, 128, 1, 1)", "float32"), "logits": ("(1, 10)", "float32"),
            },
            "v1_cnn_forward": {"features": ("(1, 256, 4, 4)", "float32"), "logits": ("(1, 4)", "float32")},
            "v1_live_perception": {
                "frame_bgr": ("(720, 1280, 3)", "uint8"), "roi_batch": ("(2, 3, 64, 64)", "float32"),
                "lane_probabilities": ("(2, 4)", "float32"),
            },
        }.items():
            with self.subTest(probe_shape=probe_id):
                tensors = {t["name"]: (t["shape"], t["dtype"]) for t in snapshots[probe_id]["tensors"]}
                self.assertEqual({name: tensors[name] for name in expected}, expected)


class HTTPTests(ProbeAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(ROOT, port=0)
        cls.worker = Thread(
            target=cls.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        cls.worker.start()
        cls.addClassCleanup(cls.stop_server)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def stop_server(cls):
        try:
            cls.server.shutdown()
        finally:
            cls.server.server_close()
        cls.worker.join(timeout=5)
        if cls.worker.is_alive():
            raise AssertionError("HTTP 服务线程未停止。")
        if cls.server.socket.fileno() != -1:
            raise AssertionError("HTTP 服务套接字未关闭。")

    def request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        request = Request(self.base_url + path, data=data, headers=headers)
        try:
            response = urlopen(request, timeout=45)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers.get_content_type(), response.read()

    def request_json(self, path, payload=None):
        status, content_type, body = self.request(path, payload)
        self.assertEqual(content_type, "application/json")
        return status, json.loads(body)

    def test_serving_static_assets(self):
        self.assertTrue(self.worker.is_alive())
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        for path, mime in (("/", "text/html"), ("/styles.css", "text/css"), ("/app.js", "text/javascript")):
            with self.subTest(path=path):
                status, content_type, content = self.request(path)
                self.assertEqual(status, 200)
                self.assertEqual(content_type, mime)
                self.assertTrue(content)

    def test_probe_serves_learner_todo_and_solution_snapshot(self):
        probe_id = "v1_transforms"
        status, result = self.request_json("/api/probe", {"probe_id": probe_id, "mode": "learner"})
        self.assertEqual(status, 200)
        self.assert_probe_payload(result, probe_id)
        self.assertEqual(result["source_used"], "learner")

        status, result = self.request_json("/api/probe", {"probe_id": probe_id, "mode": "solution"})
        self.assertEqual(status, 200)
        self.assert_probe_payload(result, probe_id)
        self.assertTrue(result["ok"], result["error"])
        self.assertIn(result["source_used"], {"solution", "builtin"})
        self.assertTrue(result["tensors"])
        self.assertTrue(result["images"])

    def test_probe_rejects_unknown_id_and_mode(self):
        for payload in (
            {"probe_id": "unknown_viz_probe", "mode": "auto"},
            {"probe_id": "v1_transforms", "mode": "unknown"},
        ):
            with self.subTest(payload=payload):
                status, body = self.request_json("/api/probe", payload)
                self.assertEqual(status, 400)
                self.assertTrue(body["error"])

    def test_source_blocks_traversal_and_paths_outside_allowed_directories(self):
        for query in (
            "file=../README.md",
            "file=src/../scripts/viz_pipeline.py",
            "file=src%2F%2e%2e%2FREADME.md",
            "file=src%5C..%5CREADME.md",
            "file=src%2F..%20%2FREADME.md",
            "file=%2Fsrc%2Fviz%2Fserver.py",
            "file=C%3A%5CWindows%5Cwin.ini",
            "file=labs/01_tensor_and_autograd.ipynb",
            "file=src/viz/server.py&file=scripts/viz_pipeline.py",
        ):
            with self.subTest(query=query):
                status, body = self.request_json(f"/api/snippet?{query.replace('file=', 'ref=')}" )
                self.assertIn(status, {400, 403, 404})
                self.assertTrue(body["error"])
                self.assertNotIn("content", body)


    def test_contract(self):
        status, course = self.request_json("/api/course")
        assert status == 200 and course == COURSE and course["schema_version"] == 3
        order = "raw dataset transform batch forward logits loss backward step evaluate".split()
        assert [s["id"] for s in course["slots"]] == order
        assert course["topology"]["main_order"] == order[:-1]
        assert course["topology"]["eval_branch"]["from"] == "step"
        assert {x["symbol"] for x in course["dim_roles"].values() if x["semantic_color"]} == set("BCHWK")
        nodes = []
        assert [s["id"] for s in course["stages"]] == ["lab02", "lab03", "v1"]
        for stage in course["stages"]:
            assert list(stage["bindings"]) == order
            nodes.extend(stage["bindings"].values())
        assert [[len(t["nodes"]) for t in c["tracks"]] for c in course["capsules"]] == [[2, 4], [4]]
        for c in course["capsules"]:
            for track in c["tracks"]:
                for node in track["nodes"]:
                    assert node["L3_view"]["probe_id"] in PROBE_IDS
                    nodes.append(node)
        assert {i for n in nodes for i in n["progress_ids"]} == set(scan_progress(ROOT)["node_status"])
        assert len({n["node_id"] for n in nodes}) == 40
        assert {n["L3_view"]["kind"] for n in nodes} == set(
            "image_raw dataset_sample transform_compare batch_stack flatten_mlp fmap_strip "
            "logits_bars loss_scalar grad_panel param_delta eval_branch probe_view".split())
        snippets = {}
        for ref in SNIPPET_REGISTRY:
            status, data = self.request_json("/api/snippet?ref=" + ref)
            assert status == 200, ref
            assert "outputs" not in data and str(ROOT) not in data["content"]
            assert (ROOT / data["file"]).is_file()
            snippets[ref] = data["content"]
        for item in course["slots"] + nodes[30:]:
            short = item["short"].strip()
            assert 0 < len(short) <= (8 if short.isascii() else 4)
        for node in nodes:
            shape, view, code, tips = (node[k] for k in ("L2_shape", "L3_view", "L5_code", "L6_tips"))
            for port in shape["inputs"] + shape["outputs"]:
                assert all(role in course["dim_roles"] for _, role in port["dims"])
            visible = [node["L1_what"], shape["note"], view["caption"], node["reuse_note"] or ""]
            assert sum(len(t.strip()) for t in visible) <= 160
            for value, limit in zip(visible + [code["todo_hint"], tips["pitfall"], tips["cpp"]],
                                    [45, 45, 40, 35, 45, 70, 70], strict=True):
                assert len(value.strip()) <= limit
            assert code["ref"] in snippets and (not code["solution_ref"] or code["solution_ref"] in snippets)
            assert 1 <= len(node["L4_api"]) <= 3
            for api in node["L4_api"]:
                assert all(len(desc.strip()) <= 30 for _, desc in api["params"])
                assert api["line"] in [s.strip() for s in snippets[api["ref"]].splitlines()], api

    def test_progress_and_revision(self):
        # 真实仓库只做与学习进度无关的结构断言；具体进度规则见 test_focus_rules 等夹具测试。
        status, data = self.request_json("/api/progress")
        assert status == 200 and len(data["tasks"]) == 28
        stages = [s["id"] for s in COURSE["stages"]]
        slots = [s["id"] for s in COURSE["slots"]]
        assert data["focus"]["stage"] in stages and data["focus"]["slot"] == "raw"
        assert data["next_task"] is None or (
            data["next_task"]["stage"] in stages and data["next_task"]["slot"] in slots)
        assert [s for s in data["stage_summary"]] == stages
        assert [s["total"] for s in data["stage_summary"].values()] == [6, 4, 6]
        for e in data["residual_placeholders"]:
            assert e["task_id"] in data["tasks"] and e["line"] > 0
        for path, body in [("/api/snippet?ref=lab02.mlp&revision=old", None),
                           ("/api/trace", dict(REQUEST, revision="old"))]:
            status, error = self.request_json(path, body)
            assert status == 409 and error["current_revision"] == data["revision"]

    def test_security(self):
        for path in ["/api/state", "/api/source", "/api/v3/course", "/js/../server.py"]:
            assert self.request(path)[0] == 404
        for payload in [dict(REQUEST, seed=True), dict(REQUEST, extra=0), [],
                        dict(REQUEST, pick={"by":"index","value":6000}),
                        dict(REQUEST, pick={"by":"random","value":1})]:
            assert self.request("/api/trace", payload)[0] == 400
        for headers, body, expected in [
            ([("Host","evil.test")], b"{}", 403), ([("Host","local"),("Host","local")], b"{}",403),
            ([("Origin","https://example.org")],b"{}",403),
            ([("Transfer-Encoding","chunked")], b"{}",400), ([("Content-Type","text/plain")], b"{}",415),
            ([],b'{"a":1,"a":2}',400), ([],b"x"*16385,413), ([],b"\xff",400),
            ([("Content-Length","2"),("Content-Length","2")],b"{}",400)]:
            conn = HTTPConnection(*self.server.server_address)
            keys = dict(headers)
            conn.putrequest("POST","/api/trace",skip_host="Host" in keys)
            for name, val in headers:
                conn.putheader(name, self.base_url[7:] if val=="local" else val)
            if "Content-Length" not in keys:
                conn.putheader("Content-Length", str(len(body)))
            if "Content-Type" not in keys:
                conn.putheader("Content-Type","application/json")
            conn.endheaders(body)
            response = conn.getresponse()
            assert response.status == expected and "Access-Control-Allow-Origin" not in response.headers
            assert response.headers["Cache-Control"] == "no-store"
            assert json.loads(response.read())["code"]
            conn.close()


    def test_trace_and_probe_isolation(self):
        state = torch.get_rng_state()
        threads = torch.get_num_threads()
        body = dict(REQUEST,seed=131)
        probe = {"probe_id":"lab01_autograd"}
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda args:self.request_json(*args),[("/api/trace",body),("/api/probe",probe)]*2))
        assert all(status==200 for status,_ in results)
        assert results[:2]==results[2:]
        assert torch.equal(state,torch.get_rng_state()) and threads==torch.get_num_threads()

    def test_http_traces(self):
        for key in ("lab02","lab02","lab03","v1"):
            body = REQUEST if key=="lab02" else dict(REQUEST,stage=key,pick={"by":"class","value":0})
            start = time.perf_counter()
            status,_,raw = self.request("/api/trace",body)
            elapsed = time.perf_counter()-start
            assert status==200 and len(raw)<=512*1024
            data = json.loads(raw)
            assert set(data["steps"])=={s["id"] for s in COURSE["slots"]}
            if key=="lab02":
                if hasattr(self,"previous"):
                    assert elapsed<1 and self.previous==data
                self.previous = data
                assert data["data_mode"]=="real"
                # 来源取决于学习者当前进度；具体降级行为由 test_rollback 夹具测试覆盖。
                assert all(data["origins"][s]["impl"] in {"learner","reference"}
                           for s in ("forward","backward","step","evaluate"))
            else:
                assert elapsed<3
                assert data["data_mode"]=="synthetic"
                assert len(data["steps"]["forward"]["cnn"]["stages"])==(3 if key=="lab03" else 4)
                if key=="v1":
                    weights = data["steps"]["loss"]["class_weights"]
                    assert weights[0]<weights[1]==weights[2]==weights[3]
            def check_png(value):
                if isinstance(value,dict):
                    for v in value.values():
                        check_png(v)
                elif isinstance(value,list):
                    for v in value:
                        check_png(v)
                elif isinstance(value,str) and value.startswith("data:image/"):
                    png=base64.b64decode(value.split(",")[1],validate=True)
                    assert png.startswith(bytes.fromhex("89504e470d0a1a0a")) and png.endswith(bytes.fromhex("49454e44ae426082"))
            check_png(data)


REQUEST = {"stage":"lab02","pick":{"by":"class","value":9},"seed":42}

def test_numeric_single_step():
    result = trace(ROOT,REQUEST)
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
    # 学习者 notebook 位置放参考答案的完整实现：夹具内容固定，不随学习者作业进度变化。
    for path, source in ((LAB02, SOLUTION_LAB02), (SOLUTION_LAB02, SOLUTION_LAB02)):
        (tmp_path/path).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/source,tmp_path/path)
    folder = tmp_path/"_lab_data/FashionMNIST/raw"
    folder.mkdir(parents=True)
    for name,count in (("train",6000),("t10k",1000)):
        (folder/f"{name}-images-idx3-ubyte").write_bytes(struct.pack(">4I",2051,count,28,28)+bytes(range(196))*4*count)
        (folder/f"{name}-labels-idx1-ubyte").write_bytes(struct.pack(">2I",2049,count)+bytes(range(10))*(count//10))
    return tmp_path


def test_idx(project):
    folder = project/"_lab_data/FashionMNIST/raw"
    with patch.dict(sys.modules,{"torchvision":None}):
        baseline = trace(project,REQUEST)
        for path in list(folder.iterdir()):
            path.with_suffix(".gz").write_bytes(gzip.compress(path.read_bytes()))
            path.unlink()
        assert trace(project,REQUEST)["steps"]==baseline["steps"]
    path = folder/"train-labels-idx1-ubyte.gz"
    data = gzip.decompress(path.read_bytes())
    for content in (b"0000"+data[4:],data[:-1],data[:-1]+bytes([10]),None):
        if content:
            path.write_bytes(gzip.compress(content))
        else:
            path.unlink()
        with pytest.raises(ApiError) as error:
            trace(project,REQUEST)
        assert error.value.status==422
        assert error.value.payload["code"]==("data_invalid" if content else "data_missing")


def test_progress_transitions(project):
    notebook = project/LAB02
    original = json.loads(notebook.read_text(encoding="utf8"))
    for done,slot in ((3,"forward"),(4,"backward"),(5,"evaluate"),(6,"transform")):
        old = revision(project)
        cells = list(original["cells"])
        for task in ["SimpleMLP","train_one_epoch","evaluate"][done-3:]:
            cells.append({"cell_type":"code","source":("class SimpleMLP: pass" if task=="SimpleMLP" else
                         f"def {task}(*args): raise NotImplementedError")})
        notebook.write_text(json.dumps({"cells":cells}),encoding="utf8")
        data = get_progress(project)
        assert data["revision"]!=old
        assert data["stage_summary"]["lab02"]["done"]==done
        assert data["next_task"]["slot"]==slot
        assert data["focus"]=={"stage":"lab02","slot":"raw"}
        with pytest.raises(ApiError) as error:
            trace(project,dict(REQUEST,revision=old))
        assert error.value.status==409


def test_rollback(project):
    path = project/LAB02
    raw = path.read_text(encoding="utf8")
    baseline = trace(project,REQUEST)
    path.write_text('{"cells":[]}',encoding="utf8")
    assert trace(project,REQUEST)["steps"]==baseline["steps"]
    for old,new,slot in [
        ("return self.net(x)","raise RuntimeError()","forward"),
        ("return self.net(x)","return self.net(x)[:, :2]","forward"),
        ("return self.net(x)","return self.net(x)*float('nan')","forward"),
        ("loss.backward()","if False: loss.backward()","backward"),
        ("optimizer.step()","if False: optimizer.step()","backward"),
        ("model.eval()","model.eval(); next(model.parameters()).add_(1)","evaluate"),
        ("def train_one_epoch(","def missing_train(","backward"),
    ]:
        assert old in raw
        path.write_text(raw.replace(old,new),encoding="utf8")
        progress = scan_progress(project)
        result = trace(project,REQUEST)
        assert result["origins"][slot]["impl"]=="reference"
        if slot=="backward":
            assert result["origins"]["forward"]["impl"]=="learner"
        assert result["steps"]==baseline["steps"]
        assert progress==scan_progress(project)


def test_residual_placeholder(project):
    path = project/LAB02
    clean = path.read_text(encoding="utf8")
    notebook = json.loads(clean)
    for cell in notebook["cells"]:
        lines = cell["source"] if isinstance(cell["source"], list) else cell["source"].splitlines(keepends=True)
        hits = [i for i, line in enumerate(lines) if line.strip() == "return self.net(x)"]
        if cell["cell_type"] == "code" and hits:
            lines.insert(hits[0] + 1, '        raise NotImplementedError("TODO(Learner): 请完成 SimpleMLP.forward()")\n')
            cell["source"] = lines
            break
    else:
        raise AssertionError("参考 notebook 中没有找到 SimpleMLP.forward 的 return 行")
    path.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf8")
    data = get_progress(project)
    assert data["tasks"]["simple_mlp"]["status"] == "completed"
    assert [(e["task_id"], e["file"]) for e in data["residual_placeholders"]] == [("simple_mlp", LAB02)]
    assert trace(project, REQUEST)["origins"]["forward"]["impl"] == "learner"
    path.write_text(clean, encoding="utf8")
    assert get_progress(project)["residual_placeholders"] == []


def _scan_with(overrides):
    """真实扫描结果的结构 + 人为指定的学习任务状态（仓库提供的 ready 任务保持不变）。"""
    real = scan_progress(ROOT)
    tasks = {k: dict(v) for k, v in real["node_status"].items()}
    stage_ids = {"lab02": "stage2_lab02", "lab03": "stage3_lab03", "v1": "stage4_v1_train"}
    for stage, state in overrides.items():
        for task in TASKS[stage_ids[stage]]:
            if tasks[task]["status"] != "ready":
                tasks[task]["status"] = state(task) if callable(state) else state
    return dict(real, node_status=tasks, residual_placeholders=[])


@pytest.mark.parametrize("overrides,focus,next_task", [
    ({"lab02": "upcoming", "lab03": "upcoming", "v1": "upcoming"}, "lab02", {"stage": "lab02", "slot": "dataset"}),
    ({"lab02": "completed", "lab03": "upcoming", "v1": "upcoming"}, "lab02", {"stage": "lab03", "slot": "transform"}),
    ({"lab02": "completed", "lab03": lambda t: "in_progress" if t == "conv_stage1" else "upcoming", "v1": "upcoming"},
     "lab03", {"stage": "lab03", "slot": "forward"}),
    ({"lab02": "completed", "lab03": "completed", "v1": "completed"}, "v1", None),
])
def test_focus_rules(overrides, focus, next_task):
    with patch("src.viz.progress.scan_progress", return_value=_scan_with(overrides)):
        data = get_progress(ROOT)
    assert data["focus"] == {"stage": focus, "slot": "raw"}
    assert data["next_task"] == next_task

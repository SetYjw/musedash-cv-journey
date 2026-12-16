"""Check the catalog, live repository progress, probes, and local HTTP API."""

import ast
import base64
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.viz.catalog import LAB02, get_catalog, get_node, get_structure
from src.viz.prober import list_probe_ids, run_probe
from src.viz.scanner import scan_progress
from src.viz.server import create_server


ROOT = Path(__file__).resolve().parents[1]
STAGE_IDS = [
    "stage1_lab01",
    "stage2_lab02",
    "stage3_lab03",
    "stage4_v1_train",
    "stage5_v1_live",
]
PIPELINES_BY_STAGE = dict(zip(STAGE_IDS, (
    ["lab01_preprocess_pipe", "lab01_autograd_pipe"], ["lab02_mlp_pipe"],
    ["lab03_cnn_pipe"], ["v1_train_pipe"], ["v1_live_pipe"],
), strict=True))
STRUCTURES_BY_STAGE = dict(zip(STAGE_IDS, (
    ["s_lab01_raw_batch", "s_lab01_nchw_batch", "s_lab01_reg_samples", "s_lab01_params_grad"],
    ["s_lab02_dataset", "s_lab02_images_batch", "s_lab02_labels_batch",
     "s_lab02_mlp_logits", "s_lab02_ce_loss"],
    ["s_lab03_cifar_batch", "s_lab03_stage1_fmap", "s_lab03_stage3_fmap",
     "s_lab03_pooled", "s_lab03_logits"],
    ["s_v1_dataset", "s_v1_slice_tensor", "s_v1_train_batch", "s_v1_class_weights",
     "s_v1_cnn_features", "s_v1_logits_and_metrics"],
    ["s_live_frame_bgr", "s_live_roi_batch", "s_live_perception", "s_live_key_actions"],
), strict=True))
CATALOG_FIELDS = {"schema_version", "stages", "pipelines", "nodes", "edges", "structures"}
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


class CatalogTests(unittest.TestCase):
    def assert_text_fields(self, obj, *fields):
        for field in fields:
            self.assertIsInstance(obj[field], str, field)
            self.assertTrue(obj[field].strip(), field)

    def test_stage_overviews_and_node_cards(self):
        catalog = get_catalog()
        self.assertEqual(set(catalog), CATALOG_FIELDS)
        self.assertEqual(catalog["schema_version"], 2)
        stages = catalog["stages"]
        self.assertEqual([stage["id"] for stage in stages], STAGE_IDS)
        self.assertEqual([stage["order"] for stage in stages], list(range(1, 6)))

        for stage in stages:
            with self.subTest(stage=stage["id"]):
                self.assertIs(type(stage["order"]), int)
                self.assert_text_fields(stage, "title", "short_title", "subtitle", "goal")
                self.assertIsInstance(stage["files"], list)
                self.assertTrue(stage["files"])
                self.assertTrue(all((ROOT / filename).is_file() for filename in stage["files"]))
                stage_id = stage["id"]
                self.assertEqual(stage["pipeline_ids"], PIPELINES_BY_STAGE[stage_id])
                self.assertEqual(stage["structure_ids"], STRUCTURES_BY_STAGE[stage_id])
                overview = stage["overview"]
                self.assert_text_fields(overview, "summary", "next_action")
                self.assertIn(len(overview["storyline"]), {3, 4})
                self.assertIn(len(overview["key_takeaways"]), {2, 3})
                for key in ("storyline", "key_takeaways"):
                    self.assertIsInstance(overview[key], list)
                    self.assertTrue(all(isinstance(item, str) and item.strip() for item in overview[key]))

        nodes = {node["id"]: node for node in catalog["nodes"]}
        self.assertEqual(len(nodes), 28)
        self.assertEqual(len(catalog["nodes"]), 28)
        self.assertNotIn("train_eval_loop", nodes)
        self.assertEqual({node["stage_id"] for node in nodes.values()}, set(STAGE_IDS))
        for node_id, node in nodes.items():
            with self.subTest(node=node_id):
                self.assertEqual(node, get_node(node_id))
                self.assertIn(node["kind"], {"data", "object", "function", "module"})
                self.assert_text_fields(node, "id", "title", "subtitle", "badge_shape", "plain_summary")
                reference = node["source_ref"]
                self.assert_text_fields(reference, "file", "symbol")
                self.assertTrue((ROOT / reference["file"]).is_file(), reference["file"])
                self.assertIn(node["probe_id"], PROBE_IDS | {None})
                self.assert_text_fields(node["progress_target"], "type", "file", "check")
                self.assertEqual(node["progress_target"]["file"], reference["file"])
                self.assert_text_fields(
                    node["shape_transform"],
                    "before_label", "before_shape", "after_label", "after_shape", "changed_note",
                )
                self.assertIsInstance(node["key_calls"], list)
                self.assertIn(len(node["key_calls"]), range(2, 5))
                self.assertTrue(all(isinstance(call, str) and call.strip() for call in node["key_calls"]))

                cards = node["cards"]
                self.assert_text_fields(cards["io"], "input_type", "input_shape", "output_type", "output_shape")
                self.assert_text_fields(cards["anatomy"], "what_is_it", "cpp_analogy", "called_by")
                for key in ("holds", "calls"):
                    self.assertIsInstance(cards["anatomy"][key], list)
                    self.assertTrue(all(isinstance(item, str) for item in cards["anatomy"][key]))
                self.assert_text_fields(cards["why"], "purpose", "if_omitted")
        self.assertIsNone(get_node("unknown_viz_node"))

        listed = list_probe_ids()
        self.assertIsInstance(listed, list)
        self.assertEqual(len(listed), len(PROBE_IDS))
        self.assertEqual(set(listed), PROBE_IDS)
        self.assertEqual({node["probe_id"] for node in nodes.values()} - {None}, PROBE_IDS)

    def test_pipeline_membership_and_edges(self):
        catalog = get_catalog()
        nodes = {node["id"]: node for node in catalog["nodes"]}
        structures = {structure["id"]: structure for structure in catalog["structures"]}
        pipelines = catalog["pipelines"]
        self.assertEqual([pipe["id"] for pipe in pipelines], [
            pipeline_id for stage in STAGE_IDS for pipeline_id in PIPELINES_BY_STAGE[stage]
        ])
        self.assertEqual(catalog["edges"], [edge for pipe in pipelines for edge in pipe["edges"]])
        self.assertEqual(len({edge["id"] for edge in catalog["edges"]}), len(catalog["edges"]))
        self.assertCountEqual([
            node_id for pipe in pipelines for lane in pipe["lanes"] for node_id in lane["step_ids"]
        ], nodes.keys())

        for pipe in pipelines:
            with self.subTest(pipeline=pipe["id"]):
                self.assertIn(pipe["id"], PIPELINES_BY_STAGE[pipe["stage_id"]])
                self.assert_text_fields(pipe, "title", "subtitle")
                if pipe["id"] in {"lab01_preprocess_pipe", "lab03_cnn_pipe"}:
                    self.assertIsNone(pipe["loop_context"])
                else:
                    self.assert_text_fields(pipe["loop_context"], "outer_label", "inner_label", "cycle_note")

                lane_ids = [lane["id"] for lane in pipe["lanes"]]
                self.assertEqual(len(lane_ids), len(set(lane_ids)))
                steps = []
                for lane in pipe["lanes"]:
                    self.assert_text_fields(lane, "id", "title", "badge", "description")
                    self.assertIn(lane["role"], {"setup", "main", "auxiliary", "train", "eval"})
                    self.assertIs(type(lane["is_loop_body"]), bool)
                    self.assertIsInstance(lane["step_ids"], list)
                    self.assertTrue(lane["step_ids"])
                    for node_id in lane["step_ids"]:
                        node = nodes[node_id]
                        self.assertEqual(
                            (node["stage_id"], node["pipeline_id"], node["lane_id"]),
                            (pipe["stage_id"], pipe["id"], lane["id"]),
                        )
                    steps.extend(lane["step_ids"])

                endpoints = set()
                for edge in pipe["edges"]:
                    self.assertEqual(set(edge), {
                        "id", "pipeline_id", "stage_id", "source", "target",
                        "label", "shape_hint", "structure_id", "kind",
                    })
                    self.assert_text_fields(edge, "id", "label", "shape_hint")
                    self.assertEqual(edge["pipeline_id"], pipe["id"])
                    self.assertEqual(edge["stage_id"], pipe["stage_id"])
                    self.assertIn(edge["kind"], {"flow", "branch", "merge", "loop_back"})
                    endpoints.update((edge["source"], edge["target"]))
                    self.assertNotEqual(edge["source"], edge["target"])
                    if edge["structure_id"] is not None:
                        structure = structures[edge["structure_id"]]
                        self.assertEqual(structure["stage_id"], pipe["stage_id"])
                        self.assertIn(edge["source"], structure["flow_links"]["produced_by"])
                        self.assertIn(edge["target"], structure["flow_links"]["consumed_by"])
                self.assertEqual(endpoints, set(steps))

    def test_pipeline_branching_and_shape_paths(self):
        catalog = get_catalog()
        pipelines = {pipe["id"]: pipe for pipe in catalog["pipelines"]}
        expected_edges = {
            "lab01_preprocess_pipe": {("raw_nhwc_tensor", "preprocess_batch", "flow")},
            "lab01_autograd_pipe": {
                ("linear_forward", "mse_loss", "flow"), ("mse_loss", "autograd_backward", "flow"),
                ("autograd_backward", "sgd_step", "flow"), ("sgd_step", "linear_forward", "loop_back"),
            },
        }
        for pipeline_id, expected in expected_edges.items():
            self.assertEqual(
                {(e["source"], e["target"], e["kind"]) for e in pipelines[pipeline_id]["edges"]}, expected
            )

        mlp = pipelines["lab02_mlp_pipe"]
        self.assertEqual({lane["role"]: lane["step_ids"] for lane in mlp["lanes"]}, {
            "setup": ["fashion_dataset", "dataloader_batch"], "main": ["simple_mlp", "cross_entropy"],
            "train": ["train_loop"], "eval": ["eval_loop"],
        })
        self.assertTrue({
            ("cross_entropy", "train_loop", "branch"), ("cross_entropy", "eval_loop", "branch"),
            ("train_loop", "simple_mlp", "loop_back"),
        } <= {(e["source"], e["target"], e["kind"]) for e in mlp["edges"]})
        self.assertEqual(get_node("train_loop")["source_ref"], {"file": LAB02, "symbol": "train_one_epoch"})
        self.assertEqual(get_node("eval_loop")["source_ref"], {"file": LAB02, "symbol": "evaluate"})
        self.assertEqual(get_node("train_loop")["key_calls"], [
            "model.train()", "optimizer.zero_grad()", "loss.backward()", "optimizer.step()",
        ])
        self.assertTrue({"model.eval()", "torch.inference_mode()"} <= set(get_node("eval_loop")["key_calls"]))

        self.assertEqual(
            [edge["shape_hint"] for edge in pipelines["lab03_cnn_pipe"]["edges"]],
            ["(B, 3, 32, 32)", "(B, 32, 16, 16)", "(B, 128, 4, 4)", "(B, 128, 1, 1)"],
        )
        self.assertEqual(pipelines["lab03_cnn_pipe"]["lanes"][0]["step_ids"], [
            "cifar_transforms", "conv_stage1", "conv_stage2_3", "adaptive_avg_pool", "linear_head",
        ])
        self.assertEqual(get_node("linear_head")["shape_transform"]["after_shape"], "(B, 10)")
        train = pipelines["v1_train_pipe"]
        self.assertEqual([(lane["role"], lane["step_ids"], lane["is_loop_body"]) for lane in train["lanes"]], [
            ("setup", ["musedash_dataset", "v1_transforms"], False),
            ("auxiliary", ["class_weights"], False),
            ("train", ["simple_musedash_cnn", "trainer_amp_loop"], True),
            ("eval", ["checkpoint_eval"], True),
        ])
        self.assertTrue({
            ("musedash_dataset", "class_weights", "branch"), ("class_weights", "trainer_amp_loop", "merge"),
            ("trainer_amp_loop", "simple_musedash_cnn", "loop_back"),
        } <= {(e["source"], e["target"], e["kind"]) for e in train["edges"]})

        live = pipelines["v1_live_pipe"]
        live_steps = ["window_capture", "roi_crop", "window_perception", "v1_rule_controller", "input_driver"]
        self.assertEqual(live["lanes"][0]["step_ids"], live_steps)
        self.assertEqual([(edge["source"], edge["target"]) for edge in live["edges"] if edge["kind"] == "flow"],
                         list(zip(live_steps, live_steps[1:])))
        self.assertTrue(any(edge["kind"] == "loop_back" for edge in live["edges"]))
        self.assertIn("60 FPS", live["loop_context"]["outer_label"])

    def test_structure_guide_has_axes_evolution_slices_and_round_trip_links(self):
        catalog = get_catalog()
        nodes = {node["id"]: node for node in catalog["nodes"]}
        structures = {structure["id"]: structure for structure in catalog["structures"]}
        self.assertEqual(len(structures), 24)
        self.assertEqual(len(catalog["structures"]), 24)
        axis_roles = {"batch", "channel", "height", "width", "feature", "class", "field"}

        for structure_id, structure in structures.items():
            with self.subTest(structure=structure_id):
                self.assertEqual(get_structure(structure_id), structure)
                self.assertIn(structure_id, STRUCTURES_BY_STAGE[structure["stage_id"]])
                self.assertIn(structure["category"], {"dataset", "tensor", "scalar", "object"})
                if structure.get("probe_id") is not None:
                    self.assertIn(structure["probe_id"], PROBE_IDS)
                    self.assertTrue(any(
                        n["stage_id"] == structure["stage_id"] and n["probe_id"] == structure["probe_id"]
                        for n in nodes.values()
                    ))
                self.assert_text_fields(structure, "name", "code_name", "summary", "shape_display", "dtype", "value_range")
                self.assertIsInstance(structure.get("extra_note", ""), str)
                self.assertIsInstance(structure["axes"], list)
                self.assertTrue(structure["axes"])
                for axis in structure["axes"]:
                    self.assert_text_fields(axis, "axis", "symbol", "size", "meaning", "example", "color_role")
                    self.assertIn(axis["color_role"], axis_roles)
                    self.assertFalse(axis["size"].lstrip().startswith("-"))
                self.assert_text_fields(
                    structure["evolution"], "from_label", "from_shape", "current_shape", "to_label", "to_shape", "why_changed",
                )
                self.assertEqual(structure["evolution"]["current_shape"], structure["shape_display"])
                self.assertIsInstance(structure["slices"], list)
                self.assertIn(len(structure["slices"]), {2, 3, 4})
                self.assertEqual(
                    len({item["expr"] for item in structure["slices"]}), len(structure["slices"])
                )
                for item in structure["slices"]:
                    self.assert_text_fields(item, "expr", "result_shape", "meaning")
                    expr = ast.parse(item["expr"], mode="eval").body
                    self.assertIsInstance(expr, (ast.Attribute, ast.Call, ast.Subscript))

                links = structure["flow_links"]
                self.assertEqual(set(links), {"produced_by", "consumed_by"})
                if structure_id != "s_lab01_reg_samples":
                    self.assertTrue(links["produced_by"])
                pipeline_ids = set()
                for linked_nodes in links.values():
                    self.assertIsInstance(linked_nodes, list)
                    self.assertEqual(len(linked_nodes), len(set(linked_nodes)))
                    for node_id in linked_nodes:
                        self.assertEqual(nodes[node_id]["stage_id"], structure["stage_id"])
                        self.assertIn(structure_id, nodes[node_id]["structure_ids"])
                        pipeline_ids.add(nodes[node_id]["pipeline_id"])
                self.assertEqual(len(pipeline_ids), 1)

        for node_id, node in nodes.items():
            with self.subTest(node=node_id):
                self.assertIsInstance(node["structure_ids"], list)
                self.assertIn(len(node["structure_ids"]), {1, 2, 3})
                self.assertEqual(len(node["structure_ids"]), len(set(node["structure_ids"])))
                for structure_id in node["structure_ids"]:
                    structure = structures[structure_id]
                    self.assertEqual(node["stage_id"], structure["stage_id"])
                    flow_links = structure["flow_links"]
                    self.assertIn(node_id, flow_links["produced_by"] + flow_links["consumed_by"])
        self.assertIsNone(get_structure("unknown_viz_structure"))

    def test_catalog_accessors_do_not_expose_shared_state(self):
        catalog = get_catalog()
        node_id = catalog["nodes"][0]["id"]
        structure_id = catalog["structures"][0]["id"]
        catalog["pipelines"][0]["lanes"][0]["step_ids"].clear()
        get_node(node_id)["structure_ids"].clear()
        get_structure(structure_id)["axes"].clear()
        self.assertTrue(get_catalog()["pipelines"][0]["lanes"][0]["step_ids"])
        self.assertTrue(get_node(node_id)["structure_ids"])
        self.assertTrue(get_structure(structure_id)["axes"])


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.progress = scan_progress(ROOT)
        cls.nodes = get_catalog()["nodes"]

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
            for rel in (
                "labs/01_tensor_and_autograd.ipynb",
                "labs/02_mlp_mnist_pipeline.ipynb",
                "labs/03_cnn_cifar10_visual.ipynb",
                "src/data/dataset.py",
                "src/data/transforms.py",
                "src/models/simple_cnn.py",
                "src/engine/trainer.py",
            ):
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dst)

            lab02_path = tmp_root / "labs/02_mlp_mnist_pipeline.ipynb"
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
        for mode in ("learner", "auto"):
            with self.subTest(mode=mode):
                result = run_probe("v1_transforms", mode, ROOT)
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

        for stage_id in STAGE_IDS:
            with self.subTest(stage=stage_id):
                stage_probes = [
                    snapshots[node["probe_id"]]
                    for node in get_catalog()["nodes"]
                    if node["stage_id"] == stage_id and node["probe_id"] in snapshots
                ]
                self.assertTrue(any(result["tensors"] for result in stage_probes))
                self.assertTrue(any(result["images"] for result in stage_probes))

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

    def test_state_serves_catalog_and_real_progress(self):
        status, data = self.request_json("/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(
            set(data), CATALOG_FIELDS | {"progress", "recommended_stage_id", "generated_at"}
        )
        catalog = get_catalog()
        self.assertEqual({key: data[key] for key in CATALOG_FIELDS}, catalog)
        self.assertEqual(data["schema_version"], 2)
        self.assertEqual(data["progress"], scan_progress(ROOT))
        self.assertEqual(data["recommended_stage_id"], data["progress"]["recommended_stage_id"])
        self.assertEqual(datetime.fromisoformat(data["generated_at"]).utcoffset(), timedelta(0))

    def test_probe_serves_learner_todo_and_solution_snapshot(self):
        probe_id = "v1_transforms"
        status, result = self.request_json("/api/probe", {"probe_id": probe_id, "mode": "learner"})
        self.assertEqual(status, 200)
        self.assert_learner_todo(result, probe_id)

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

    def test_source_reads_utf8_and_counts_lines(self):
        filename = "scripts/viz_pipeline.py"
        status, result = self.request_json(f"/api/source?{urlencode({'file': filename})}")
        self.assertEqual(status, 200)
        content = (ROOT / filename).read_text(encoding="utf-8-sig")
        self.assertEqual(result, {"file": filename, "lines": len(content.splitlines()), "content": content})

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
                status, body = self.request_json(f"/api/source?{query}")
                self.assertIn(status, {400, 403})
                self.assertTrue(body["error"])
                self.assertNotIn("content", body)


if __name__ == "__main__":
    unittest.main()

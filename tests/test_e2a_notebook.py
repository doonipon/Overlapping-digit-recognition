"""Notebook structure, ordering and safety-gate regression tests."""

from __future__ import annotations

import json
import hashlib
import ast
import contextlib
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import uuid
import zipfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments/e2a/E2_Train_120k_Kaggle.ipynb"


class E2ANotebookTests(unittest.TestCase):
    def setUp(self):
        self.nb = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(self.nb)
        self.codes = [cell.source for cell in self.nb.cells if cell.cell_type == "code"]

    def test_all_cells_compile_in_notebook_order_and_have_no_saved_outputs(self):
        for index, cell in enumerate(self.nb.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"E2-A/B/C/D/E notebook cell {index}", "exec")
                self.assertIsNone(cell.execution_count)
                self.assertEqual(cell.outputs, [])

    def test_shared_notebook_defaults_and_stages_are_ordered(self):
        code = "\n".join(self.codes)
        markdown = "\n".join(cell.source for cell in self.nb.cells if cell.cell_type == "markdown")
        self.assertIn("EXPERIMENT='E2-E'", code)
        self.assertIn("RUN_PREFLIGHT=True", code)
        self.assertIn("RUN_GPU_BENCHMARK=True", self.codes[0])
        self.assertIn("if not GPU_QUOTA_CONFIRMED", code)
        self.assertIn("RUN_TRAINING=True", self.codes[0])
        self.assertIn("GPU_QUOTA_CONFIRMED=True", self.codes[0])
        self.assertIn("MODE='resume'", self.codes[0])
        stage_source = [next((i for i, c in enumerate(self.codes) if token in c), -1) for token in (
            "extract_source_zip", "--preflight-only", "checkpoint_preflight=preflight_checkpoint_sink",
            "--benchmark-only", "if RUN_TRAINING:")]
        self.assertTrue(all(index >= 0 for index in stage_source), stage_source)
        self.assertEqual(stage_source, sorted(stage_source))
        sink_cell = self.codes[stage_source[2]]
        self.assertNotIn("torch.cuda", sink_cell)
        self.assertIn("RUN_CHECKPOINT_PREFLIGHT=True", self.codes[0])
        self.assertIn("require_matching_preflight", self.codes[stage_source[4]])

    def test_experiment_config_and_sink_map_cover_exactly_a_through_e(self):
        code = "\n".join(self.codes)
        markdown = "\n".join(cell.source for cell in self.nb.cells if cell.cell_type == "markdown")
        slugs = {"E2-A": "e2a", "E2-B": "e2b", "E2-C": "e2c", "E2-D": "e2d", "E2-E": "e2e"}
        for experiment in ("E2-A", "E2-B", "E2-C", "E2-D", "E2-E"):
            self.assertIn(experiment, code)
            self.assertIn(f"{slugs[experiment]}-capsnet-checkpoints", code)
        self.assertIn("Kaggle Input", markdown)
        self.assertIn("RUN_TRAINING=True", self.codes[0])

    def test_checkpoint_identity_uses_core_source_hash_not_config_hash(self):
        code = "\n".join(self.codes)
        self.assertIn("source_sha=E1_CORE_SHA", code)
        self.assertNotIn("source_sha=PREFLIGHT", code)
        self.assertIn("last_local_signature", code)

    def test_builder_pins_exact_source_manifest_bytes(self):
        from experiments.e2a.build_training_notebook import notebook

        manifest = {"schema": "e2-kaggle-source-v1", "base_commit": "74b8c224cbfb15197ee2cd04374e31bd4368a51a", "files": {}}
        raw = (json.dumps(manifest, indent=2) + "\r\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "source.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("source_manifest.json", raw)
            rendered = notebook(archive_path)
        code = "\n".join(cell.source for cell in rendered.cells if cell.cell_type == "code")
        self.assertIn(hashlib.sha256(raw).hexdigest(), code)

    def test_rendered_cells_have_no_accidental_sets_of_dicts_or_literal_fstring_fields(self):
        for cell in self.codes:
            for node in ast.walk(ast.parse(cell)):
                if isinstance(node, ast.Set):
                    self.assertFalse(any(isinstance(value, ast.Dict) for value in node.elts))
                if isinstance(node, ast.JoinedStr):
                    for part in node.values:
                        if isinstance(part, ast.Constant) and isinstance(part.value, str):
                            self.assertNotRegex(part.value, r"\{[A-Za-z_][A-Za-z_0-9]*\}")

    def test_cpu_preflight_rerun_uses_new_receipt_and_clears_previous_pass(self):
        code = next(c for c in self.codes if "--preflight-only" in c)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            paths = []

            def run(args, **kwargs):
                if "--output" in args:
                    path = Path(args[args.index("--output") + 1])
                    paths.append(path)
                    path.write_text(json.dumps(dict(training_started=False, real_test_accessed=False,
                        e1_manifest_sha256="bad" if len(paths) == 3 else "manifest",
                        gpu="NOT_CHECKED_IN_CPU_PREFLIGHT", e2_source_sha256="source",
                        data_provenance={"packed_manifest_sha256":"packed"})))
                return SimpleNamespace(stdout="", stderr="", returncode=0)

            scope = dict(RUN_PREFLIGHT=True, W=root, CODE=root, sys=sys, env={},
                         subprocess=SimpleNamespace(run=run), uuid=uuid, hashlib=hashlib, json=json,
                         E2CFG=root, E2CFG_SHA="sha", DATA=root, E0=root, APPROVAL=root, MANIFEST_SHA="manifest",
                         PACKED_SHA="packed")
            for _ in range(2):
                exec(code, scope)
                self.assertEqual(scope["PREFLIGHT"]["e1_manifest_sha256"], "manifest")
            self.assertNotEqual(paths[0], paths[1])
            with self.assertRaisesRegex(RuntimeError, "Manifest pin mismatch"):
                exec(code, scope)
            self.assertIsNone(scope["PREFLIGHT"])

    def test_snapshot_validation_rejects_previous_best_sidecar(self):
        from experiments.e2a.checkpoint_orchestration import verify_snapshot_validation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "history.json").write_text(json.dumps([
                {"epoch": 1, "validation": {"all_label_accuracy": 0.4}},
                {"epoch": 2, "validation": {"all_label_accuracy": 0.5}},
            ]))
            report = root / "best_validation.json"
            report.write_text('{"overall": {"all_label_accuracy": 0.4}}')
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_snapshot_validation(root, {"best_epoch": 2})
            report.write_text('{"overall": {"all_label_accuracy": 0.5}}')
            verify_snapshot_validation(root, {"best_epoch": 2})

    def test_benchmark_cell_leaves_mkdir_to_real_trainer(self):
        from experiments.e1 import train as core
        from experiments.e2a.performance import performance_gate

        class ReachedModelSetup(Exception):
            pass

        code = next(c for c in self.codes if "--benchmark-only" in c)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            outputs = []
            def run(args, **kwargs):
                output = Path(args[args.index("--output") + 1])
                outputs.append(output)
                self.assertFalse(output.exists())
                core_args = ["train", "--data", str(root), "--e0-zip", str(root), "--output", str(output),
                             "--approval", str(root), "--windows-acceptance-evidence", str(root)]
                with patch.object(sys, "argv", core_args), patch.object(core, "cuda_preflight", return_value={}), \
                     patch.object(core, "load_windows_accepted_training_inputs",
                                  return_value=({"model_seed": 42}, {"manifest_sha256": "manifest"}, [], [], {})), \
                     patch.object(core, "e0_validation_data"), patch.object(core, "seed_all"), \
                     patch.object(core, "CapsNet", side_effect=ReachedModelSetup):
                    with self.assertRaises(ReachedModelSetup):
                        core.main()
                self.assertTrue(output.is_dir())
                (output / "benchmark.json").write_text(json.dumps(self.packed_report()))
                child = Mock()
                child.stdout = io.StringIO("benchmark fixture\n")
                child.wait.return_value = 0
                return contextlib.nullcontext(child)
            scope=dict(RUN_GPU_BENCHMARK=True,RUN_GPU_DIAGNOSTICS=False,PROFILE_EVIDENCE_DATASET="",
                       RUN_TRAINING=False,GPU_QUOTA_CONFIRMED=True,W=root,EXPERIMENT="E2-E",os=os,
                       torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                            get_device_name=lambda _: "T4")),uuid=uuid,sys=sys,E2CFG=root,E2CFG_SHA="sha",
                       DATA=root,E0=root,APPROVAL=root,CODE=root,env={},json=json,
                       PREFLIGHT={"effective_checkpoint_config_sha256":"config"},CHECKPOINT_PREFLIGHT=None,
                       MANIFEST_SHA="manifest",PACKED_SHA="packed",performance_gate=performance_gate,
                       subprocess=SimpleNamespace(Popen=run,PIPE=subprocess.PIPE,STDOUT=subprocess.STDOUT))
            exec(code, scope)
            exec(code, scope)
            self.assertNotEqual(*outputs)
            self.assertEqual(scope["BENCHMARK"]["config_sha256"], "config")
            self.assertIn("benchmark fixture", outputs[0].with_suffix(".log").read_text())

    def test_diagnostic_evidence_preserves_completed_stage_when_next_stage_fails(self):
        from experiments.e2a.diagnostics import Evidence
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            evidence = Evidence(Path(tmp))
            evidence.emit("e1", seconds=1.0)
            evidence.handle = "fixture"
            evidence._persist = Mock(side_effect=TimeoutError("read-back timed out"))
            with self.assertRaisesRegex(RuntimeError, "Evidence persistence failed"):
                evidence.emit("e2", seconds=2.0)
            rows = [json.loads(line) for line in evidence.path.read_text().splitlines()]
            self.assertEqual([row["stage"] for row in rows], ["e1", "e2"])

    @staticmethod
    def performance_report():
        return dict(config_sha256="config",manifest_sha256="manifest",device="T4",precision="float32",
                    measured_batches=1000,train_draws=120000,batch_size=8,validation_rows=3250,
                    cases={"png":dict(epoch_seconds=450,cache_seconds=0,checkpoint_seconds=120),
                           "mmap":dict(epoch_seconds=400,cache_seconds=20,checkpoint_seconds=120)})

    @classmethod
    def packed_report(cls):
        report=cls.performance_report()
        report["packed_manifest_sha256"]="packed"
        report["cases"]={"packed":report["cases"]["mmap"]}
        return report

    def test_packed_gate_binds_dataset_and_keeps_target(self):
        from experiments.e2a.performance import performance_gate
        report=self.packed_report()
        self.assertEqual(performance_gate(report,"config","T4","packed"),"packed")
        with self.assertRaisesRegex(ValueError,"pinned packed"):
            performance_gate(report,"config","T4","wrong")
        report["cases"]["packed"]["epoch_seconds"]=601
        with self.assertRaisesRegex(ValueError,"<=600s"):
            performance_gate(report,"config","T4","packed")

    def test_packed_dataset_enforces_labels_and_exact_pixel_normalization(self):
        import numpy as np
        import torch
        from experiments.e2a.packed import PackedDataset
        from torch.utils.data import DataLoader
        images=np.resize(np.arange(256,dtype=np.uint8),(3,36,36))
        rows=[{"class_id":2},{"class_id":7},{"class_id":18}]
        labels=np.array([2,7,18],dtype=np.uint8)
        data=PackedDataset(rows,images,labels)
        actual,actual_labels=next(iter(DataLoader(data,batch_size=3,sampler=[2,0,1])))
        self.assertTrue(torch.equal(actual,torch.from_numpy(images[[2,0,1]].astype(np.float32)[:,None]/255)))
        self.assertEqual(actual_labels.tolist(),[18,2,7])
        with self.assertRaisesRegex(ValueError,"Manifest order"):
            PackedDataset(rows,images,labels[::-1])

    def test_performance_gate_blocks_slow_or_short_runs(self):
        from experiments.e2a.performance import performance_gate
        report = self.performance_report()
        self.assertEqual(performance_gate(report,"config","T4"), "mmap")
        for case in report["cases"].values():
            case["epoch_seconds"] = 700
        with self.assertRaisesRegex(ValueError, "target <=600s"):
            performance_gate(report,"config","T4")
        report["measured_batches"] = 999
        with self.assertRaisesRegex(ValueError, "incompatible"):
            performance_gate(report,"config","T4")

    def test_ephemeral_cache_matches_png_and_rejects_bad_hash(self):
        from experiments.e1 import train as core
        from experiments.e2a.performance import VerifiedMmap
        from PIL import Image
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            png=root/"test.png"
            Image.linear_gradient("L").resize((36,36)).save(png)
            rows=[dict(sample_id="fixture",image_path=png.name,class_id=42,
                       png_sha256=hashlib.sha256(png.read_bytes()).hexdigest())]
            original=core.PngData(rows,root=root)
            cache=VerifiedMmap(original,root)
            try:
                self.assertTrue(torch.equal(cache[0][0],original[0][0]))
                self.assertEqual(cache[0][1],original[0][1])
            finally:
                cache.close()
            new_root=root/"new"
            new_root.mkdir()
            rows[0]["png_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):
                VerifiedMmap(original,new_root)

    def test_budget_waits_for_readback_and_refuses_next_epoch_before_data(self):
        from experiments.e2a.runtime import SessionBudget

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            ack = Path(tmp) / "ack.json"
            times = [0]
            def sleep(seconds):
                times[0] += seconds
                ack.write_text('{"epoch":1,"sync_seconds":80}')
            gate = SessionBudget(ack, 0, 200, 20, 1000, clock=lambda: times[0], sleep=sleep)
            gate.start_epoch(1)
            times[0] = 300
            gate.start_epoch(2)
            self.assertEqual((gate.last_durable, times[0], gate.checkpoint_seconds), (1, 301, 80))
            times[0] = 800
            ack.write_text('{"epoch":2,"sync_seconds":90}')
            with self.assertRaisesRegex(TimeoutError, "before next epoch"):
                gate.start_epoch(3)

    def test_training_cells_execute_new_resume_and_failure_paths(self):
        from experiments.e2a.checkpoint_orchestration import (
            classify_kaggle_error, safe_exception_summary, training_output_path,
            verify_snapshot_validation,
        )
        from experiments.e1.kaggle_training import verify_private_dataset_metadata
        from experiments.e2a.performance import performance_gate

        train = next(c for c in self.codes if "if RUN_TRAINING:" in c)
        report = next(c for c in self.codes if "REPORT_READY:" in c)
        scenarios = ("new", "resume", "sync_failure", "final_sync_failure", "trainer_exit", "stop_timeout")
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = root / "experiments/e1/config.json"
                config.parent.mkdir(parents=True)
                config.write_text('{"budget_seconds": 7200}')
                resumed = scenario == "resume"
                epoch = 2 if resumed else 1
                base = dict(run_id="fixture", manifest_sha256="manifest", config_sha256="config",
                            source_tree_sha256="source", best_epoch=1)
                checkpoint = dict(epoch=epoch, best_epoch=1, run_id="fixture", manifest_hash="manifest",
                                  e1_state=dict(config_hash="config", source_tree_sha256="source"),
                                  history=[dict(epoch=1, validation={"all_label_accuracy": 0.4})])
                sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

                def write_epoch(folder, number):
                    folder.mkdir(parents=True, exist_ok=True)
                    for name, contents in {
                        "last.pt": str(number), "best.pt": "best",
                        "history.json": json.dumps(checkpoint["history"]),
                        "best_validation.json": '{"overall": {"all_label_accuracy": 0.4}}',
                    }.items():
                        (folder / name).write_text(contents, encoding="utf-8")
                    return {p.name: sha(p) for p in folder.iterdir()}

                def download_snapshot(*, destination, **kwargs):
                    files = write_epoch(destination, 1)
                    (destination / "checkpoint_receipt.json").write_bytes(b"fixture-receipt")
                    return {**base, "epoch": 1, "files": files}

                def snapshot(folder, destination, **kwargs):
                    files = write_epoch(destination, epoch)
                    (destination / "checkpoint_receipt.json").write_text("{}")
                    return {**base, "epoch": epoch, "files": files}

                publish = Mock(side_effect=lambda **kw: {**kw["expected_receipt"], "readback_attempts": 1})
                if scenario in {"sync_failure", "final_sync_failure", "stop_timeout"}:
                    publish.side_effect = TimeoutError("timed out")
                process = Mock()
                immediate_exit = scenario in {"trainer_exit", "final_sync_failure"}
                process.poll.side_effect = ([7 if scenario == "trainer_exit" else 0]
                                            if immediate_exit else [None, None] if scenario in {"sync_failure", "stop_timeout"} else [None, 0, 0])
                if immediate_exit:
                    process.poll.side_effect = None
                    process.poll.return_value = 7 if scenario == "trainer_exit" else 0
                process.wait.return_value = 7 if scenario == "trainer_exit" else 0
                if scenario == "stop_timeout":
                    process.wait.side_effect = [subprocess.TimeoutExpired("trainer", 30), -9]

                def launch(args, **kwargs):
                    if resumed:
                        self.assertIn("--resume", args)
                        self.assertEqual(Path(args[-1]).read_text(), "1")
                    if scenario != "trainer_exit":
                        write_epoch(Path(args[args.index("--output") + 1]), epoch)
                    return process

                popen = Mock(side_effect=launch)
                scope = dict(
                    RUN_TRAINING=True, PREFLIGHT={"effective_checkpoint_config_sha256": "config"},
                    CHECKPOINT_PREFLIGHT={"resume_epoch":1,
                        "resume_receipt_sha256":hashlib.sha256(b"fixture-receipt").hexdigest()},
                    BENCHMARK=self.packed_report(), PACKED_SHA="packed", performance_gate=performance_gate,
                    E1_CORE_SHA="source", require_matching_preflight=Mock(), MODE="resume" if resumed else "new",
                    SINK="fixture/private", RUN_ID="fixture", MANIFEST_SHA="manifest", GPU_QUOTA_CONFIRMED=True,
                    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "T4"),
                                          load=lambda *args, **kwargs: checkpoint),
                    json=json, CODE=root, state_info=lambda _: {"metadata": {"info": {"is_private": True}}},
                    verify_private_dataset_metadata=verify_private_dataset_metadata,
                    training_output_path=training_output_path, TRAIN_ROOT=root / "runs", W=root,
                    uuid=uuid, time=SimpleNamespace(monotonic=lambda: 0, time=lambda: 0, sleep=lambda _: None),
                    download_latest_snapshot=download_snapshot, download=None, upload=None,
                    restore_snapshot=lambda source, dest: write_epoch(dest, 1),
                    inspect_checkpoint_sink_for_new_run=Mock(), verify_snapshot_validation=verify_snapshot_validation,
                    sys=sys, E2CFG=config, E2CFG_SHA="sha", DATA=root, E0=root, APPROVAL=root,
                    EXPERIMENT="E2-E", os=os, env={}, Path=Path, tempfile=tempfile, csv=csv, io=io,
                    create_snapshot_when_ready=snapshot, publish_snapshot_round_trip=publish,
                    sha256_file=sha, sha_file=sha, classify_kaggle_error=classify_kaggle_error,
                    safe_exception_summary=safe_exception_summary,
                    subprocess=SimpleNamespace(Popen=popen, STDOUT=subprocess.STDOUT,
                                               TimeoutExpired=subprocess.TimeoutExpired),
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    if scenario in {"new", "resume"}:
                        exec(train, scope)
                        self.run_packed_trainer_subprocess(popen.call_args.args[0], root, resumed)
                        logs = [json.loads(line) for line in scope["sync_log"].read_text().splitlines()]
                        self.assertEqual([(x["status"], x["epoch"]) for x in logs], [("PASS", epoch)])
                        self.assertEqual(json.loads(scope["durable_ack"].read_text())["epoch"], epoch)
                        publish.assert_called_once()
                        exec(report, scope)
                        output = scope["OUT"]
                        first = (output / "e2-run-summary.json").read_bytes()
                        exec(report, scope)
                        self.assertEqual((output / "e2-run-summary.json").read_bytes(), first)
                        if scenario == "new":
                            with self.assertRaises(FileExistsError):
                                exec(train, scope)
                            popen.assert_called_once()
                            self.assertFalse(scope["REPORT_READY"])
                    elif scenario == "trainer_exit":
                        with self.assertRaisesRegex(RuntimeError, "Trainer exit=7;") as exc:
                            exec(train, scope)
                        self.assertIn(str(scope["training_log"]), str(exc.exception))
                        self.assertIn(str(scope["OUT"]), str(exc.exception))
                        publish.assert_not_called()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "Checkpoint sync failed"):
                            exec(train, scope)
                        if scenario != "final_sync_failure":
                            process.terminate.assert_called_once()
                        else:
                            process.terminate.assert_not_called()
                        if scenario == "stop_timeout":
                            process.kill.assert_called_once()
                        event = json.loads(scope["sync_log"].read_text())
                        self.assertEqual((event["status"], event["error"]["category"], event["last_durable_epoch"]),
                                         ("FAIL", "NETWORK", 0))
                        self.assertTrue((scope["OUT"] / "last.pt").is_file())
                        self.assertFalse(scope["REPORT_READY"])

    def run_packed_trainer_subprocess(self, command, root, resumed):
        """Execute the notebook's real -m entrypoint with a CPU-only core fixture."""
        fixture = root / "subprocess-fixture"
        fixture.mkdir()
        (fixture / "sitecustomize.py").write_text(
            """
import json
import os
from pathlib import Path
import sys
import numpy as np
from experiments.e1 import train as core
from experiments.e2a import packed

def load_packed(data, pin, approval, receipt):
    assert pin == "packed"
    cfg = json.loads(Path(os.environ["E2_TEST_BASE_CONFIG"]).read_text(encoding="utf-8"))
    rows = [{"class_id": 3}]
    ds = packed.PackedDataset(rows, np.zeros((1, 36, 36), dtype=np.uint8), np.array([3],dtype=np.uint8))
    return cfg, {"train_manifest_sha256": os.environ["E2_TEST_MANIFEST"],
                 "source_png_hashes_verified": 123250}, ds, ds

def core_main():
    cfg, _, rows, val_rows, provenance = core.load_windows_accepted_training_inputs(None,None,None,None)
    assert cfg["e2_experiment"]["experiment"] == "E2-E"
    assert cfg["lr"] == 0.0005 and cfg["scheduler"] == "plateau"
    assert cfg["e2_experiment"]["sampling"]["mode"] == "group_overlap_weighted"
    assert isinstance(core.PngData(rows,root=Path(".")),packed.PackedDataset)
    assert isinstance(core.e0_validation_data(val_rows,None),packed.PackedDataset)
    assert provenance["packed_manifest_sha256"] == "packed" and "--train" in sys.argv
    assert ("--resume" in sys.argv) == (os.environ["E2_TEST_RESUME"] == "yes")
    print("PACKED_E2_CLI_PASS",flush=True)

packed.load = load_packed
core.main = core_main
""", encoding="utf-8",
        )
        command = list(command)
        config = ROOT / "experiments/e2a/variants/e2-e.json"
        # The outer fixture has already written its ACK. The child simulates a fresh launch.
        command[command.index("--ack") + 1] = str(fixture / "new-launch-ack.json")
        command[command.index("--e2-config") + 1] = str(config)
        command[command.index("--expected-e2-config-sha256") + 1] = hashlib.sha256(config.read_bytes()).hexdigest()
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (fixture, ROOT / "src", ROOT))),
               "E2_TEST_BASE_CONFIG": str(ROOT / "experiments/e1/config.json"),
               "E2_TEST_MANIFEST": json.loads(config.read_text(encoding="utf-8"))["e1_manifest_sha256"],
               "E2_TEST_RESUME": "yes" if resumed else "no"}
        result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PACKED_E2_CLI_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()

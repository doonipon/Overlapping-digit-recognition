"""Regression coverage for the E1 Kaggle training bundle and notebook."""

from __future__ import annotations

import hashlib
import ast
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import nbformat
import torch
from torch import nn

from experiments.e1.kaggle_training import (
    CHECKPOINT_FILES,
    create_snapshot,
    create_snapshot_when_ready,
    inspect_checkpoint_sink_for_new_run,
    download_latest_snapshot,
    probe_checkpoint_sink,
    publish_snapshot_round_trip,
    restore_snapshot,
    verify_private_dataset_metadata,
    verify_snapshot,
    verify_source_directory,
    verify_source_bundle,
)
from overlap_digits.training.checkpoint import create_checkpoint, save_epoch_checkpoints
from experiments.e1.pipeline import BASE_COMMIT
from experiments.e1.train import e0_validation_data


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments" / "e1" / "E1_Train_120k_Kaggle_Windows_Evidence.ipynb"


class KaggleTrainingNotebookTests(unittest.TestCase):
    def test_notebook_schema_and_all_code_cell_syntax(self):
        if not NOTEBOOK.is_file():
            self.skipTest("Notebook file is not part of the source-only Kaggle bundle")
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"{NOTEBOOK.name}:cell-{index}", "exec")
                self.assertEqual(cell.outputs, [])
                self.assertIsNone(cell.execution_count)

    def test_notebook_is_training_only_and_has_all_pinned_gates(self):
        if not NOTEBOOK.is_file():
            self.skipTest("Notebook file is not part of the source-only Kaggle bundle")
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        self.assertIn("load_windows_accepted_training_inputs", code)
        self.assertIn("verify_existing_source_directory(CODE_DIR)", code)
        self.assertNotIn("restart a clean Kaggle runtime", code)
        self.assertNotIn("verify_completed_dataset(", code)
        self.assertIn("e1_pngs_preflight_scanned", code)
        self.assertIn("--windows-acceptance-evidence", code)
        self.assertIn("Runner exited 0 without last.pt", code)
        self.assertIn("source_manifest.json", code)
        self.assertIn("verify_snapshot", code)
        self.assertIn("restore_snapshot", code)
        self.assertIn("kagglehub.dataset_upload", code)
        self.assertIn("kagglehub.dataset_download", code)
        self.assertIn("def sink_state_info(handle)", code)
        self.assertIn("api.dataset_status(handle)", code)
        self.assertIn("api.dataset_metadata(handle", code)
        self.assertNotIn("api.dataset_view(", code)
        self.assertNotIn("/versions/", code)
        self.assertIn("state_info=sink_state_info", code)
        self.assertIn("force_download=True", code)
        self.assertIn("Kaggle API 2.0.2", "".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        ))
        self.assertIn("cuda_preflight", code)
        self.assertIn("--train", code)
        for pinned in (
            "7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120",
            "a6c8ce5485ef4dcad1d1e8b78371425a539056c9ee490d0f4b540a809446aabb",
            "448c96502e12104da342c471142e0a16a366a13f8412af4239a76c27a3199adb",
        ):
            self.assertIn(pinned, code)
        self.assertIn("e1-successor-v2-prefix10448-20261204/e1-successor-v2-prefix10448-20261204", code)
        self.assertIn("datasets/phngngbchminh/e1-capsnet-source", code)
        self.assertIn("datasets/phngngbchminh/e0-capsnet-validation", code)
        self.assertIn("datasets/phngngbchminh/e1-owner-approval/approval.json", code)
        self.assertIn("phngngbchminh/e1-capsnet-checkpoints", code)
        self.assertIn("actual_names != expected_names", code)
        self.assertIn("original ZIP SHA is not reasserted", code)
        self.assertNotIn("experiments.e1.run --", code)
        self.assertNotIn("full_generation", code)
        self.assertNotIn("--divisor", code)
        trainer_source=(ROOT/"experiments"/"e1"/"train.py").read_text(encoding="utf-8")
        self.assertIn("median_train_batch_end_to_end_seconds", trainer_source)
        self.assertIn("E1_PROGRESS_FINAL", trainer_source)
        self.assertIn("before the first completed epoch", trainer_source)
        for name in ("E1_Train_120k_Kaggle.ipynb", "E1_Train_120k_Kaggle_Windows_Evidence.ipynb"):
            path = ROOT / "experiments" / "e1" / name
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("dataset_view(", text)
                self.assertNotIn("/versions/", text)

    def test_notebooks_reuse_existing_source_cache_only_after_manifest_and_payload_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source"
            source.mkdir()
            payload = b"pinned E1 source\n"
            (source / "module.py").write_bytes(payload)
            files = {"module.py": hashlib.sha256(payload).hexdigest()}
            manifest = {"base_commit": BASE_COMMIT, "files": files}
            raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            (source / "source_manifest.json").write_bytes(raw)
            pin = hashlib.sha256(raw).hexdigest()
            for notebook_name, cell_id in (

                ("E1_Train_120k_Kaggle_Windows_Evidence.ipynb", "e1-win-2"),
            ):
                notebook = nbformat.read(ROOT / "experiments" / "e1" / notebook_name, as_version=4)
                cell = next(cell for cell in notebook.cells if cell.get("id") == cell_id)
                tree = ast.parse(cell.source)
                function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "verify_existing_source_directory")
                namespace = {
                    "Path": Path, "PurePosixPath": __import__("pathlib").PurePosixPath,
                    "json": json, "SOURCE_MANIFEST_SHA256": pin, "SOURCE_BASE_COMMIT": BASE_COMMIT,
                    "sha256_file": lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                }
                exec(compile(ast.Module(body=[function], type_ignores=[]), notebook_name, "exec"), namespace)
                self.assertEqual(namespace["verify_existing_source_directory"](source), manifest)
                damaged = base / (notebook_name.replace(".ipynb", "-damaged"))
                shutil.copytree(source, damaged)
                (damaged / "module.py").write_bytes(b"tampered")
                with self.assertRaisesRegex(RuntimeError, "payload checksum mismatch"):
                    namespace["verify_existing_source_directory"](damaged)

    def test_notebook_kaggle_api_202_contract_metadata_status_and_fresh_download(self):
        class KaggleApi202Fixture:
            def __init__(self): self.calls = []
            def dataset_metadata(self, handle, path):
                self.calls.append(("metadata", handle))
                target = Path(path) / "dataset-metadata.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps({"isPrivate": True, "title": "private sink"}), encoding="utf-8")
                return str(target)
            def dataset_status(self, handle):
                self.calls.append(("status", handle))
                return "ready"
            # Deliberately no dataset_view(): Kaggle API 2.0.2 does not expose it.

        class KaggleHubFixture:
            def __init__(self): self.downloads = []
            def dataset_upload(self, handle, path, **kwargs):
                return None
            def dataset_download(self, handle, *, output_dir, force_download):
                self.downloads.append((handle, output_dir, force_download))
                target=Path(output_dir); target.mkdir(parents=True)
                (target/"README.md").write_text("fresh fixture",encoding="utf-8")
                return str(target)

        for notebook_name, cell_id in (

            ("E1_Train_120k_Kaggle_Windows_Evidence.ipynb", "e1-win-4"),
        ):
            notebook=nbformat.read(ROOT/"experiments"/"e1"/notebook_name,as_version=4)
            cell=next(c for c in notebook.cells if c.get("id")==cell_id)
            tree=ast.parse(cell.source)
            names={"sink_state_info","sink_upload","sink_download"}
            nodes=[node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name in names]
            self.assertEqual({node.name for node in nodes},names)
            api=KaggleApi202Fixture(); hub=KaggleHubFixture()
            with tempfile.TemporaryDirectory() as temp:
                ns={"Path":Path,"tempfile":tempfile,"json":json,"RuntimeError":RuntimeError,
                    "verify_private_dataset_metadata":verify_private_dataset_metadata,
                    "api":api,"kagglehub":hub}
                exec(compile(ast.Module(body=nodes,type_ignores=[]),notebook_name,"exec"),ns)
                state=ns["sink_state_info"]("owner/private-sink")
                self.assertEqual(state["status"],"ready")
                verify_private_dataset_metadata(state["metadata"])
                output=Path(temp)/"reads"/"unique-target"
                returned=ns["sink_download"]("owner/private-sink",output)
                self.assertEqual(Path(returned),output)
                self.assertEqual(hub.downloads,[ ("owner/private-sink",str(output),True) ])
                with self.assertRaisesRegex(RuntimeError,"checkpoint"):
                    ns["sink_download"]("owner/private-sink",output)
            self.assertEqual(api.calls,[ ("metadata","owner/private-sink"),("status","owner/private-sink") ])

    def _make_epoch(self, run_dir: Path, epoch: int, *, best_epoch: int = 1):
        run_dir.mkdir(parents=True, exist_ok=True)
        model = nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.zero_grad()
        model(torch.ones((1, 2))).sum().backward()
        optimizer.step()
        history = [
            {"epoch": number, "train": {"loss": 1.0}, "validation": {"all_label_accuracy": 0.5}, "is_best": number == best_epoch}
            for number in range(1, epoch + 1)
        ]
        checkpoint = create_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            seed=42,
            best_val_all_label_accuracy=0.5,
            run_id="e1-test-run",
            code_commit=BASE_COMMIT,
            config={"lr": 0.001},
            preprocessing={"mode": "fixed"},
            input_size=[1, 36, 36],
            dataset_version="E1-test",
            manifest_hash="a" * 64,
            class_mapping_version=BASE_COMMIT,
        )
        checkpoint.update(
            best_epoch=best_epoch,
            history=history,
            e1_state={"config_hash": "b" * 64, "source_tree_sha256": "c" * 64, "scheduler": None, "bad_epochs": 0},
        )
        save_epoch_checkpoints(checkpoint, run_dir, is_best=(epoch == 1))
        if epoch > 1:
            best_model = nn.Linear(2, 2)
            best_optimizer = torch.optim.Adam(best_model.parameters(), lr=0.001)
            best_optimizer.zero_grad()
            best_model(torch.ones((1, 2))).sum().backward()
            best_optimizer.step()
            best = create_checkpoint(
                model=best_model,
                optimizer=best_optimizer,
                epoch=1,
                seed=42,
                best_val_all_label_accuracy=0.5,
                run_id="e1-test-run",
                code_commit=BASE_COMMIT,
                config={"lr": 0.001},
                preprocessing={"mode": "fixed"},
                input_size=[1, 36, 36],
                dataset_version="E1-test",
                manifest_hash="a" * 64,
                class_mapping_version=BASE_COMMIT,
            )
            best.update(best_epoch=1, history=history[:1], e1_state=checkpoint["e1_state"])
            torch.save(best, run_dir / "best.pt")
        (run_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")
        (run_dir / "benchmark.json").write_text(json.dumps({"status": "local-fixture"}), encoding="utf-8")
        (run_dir / "best_validation.json").write_text(json.dumps({"epoch": best_epoch}), encoding="utf-8")

    def test_checkpoint_snapshot_round_trip_preserves_optimizer_and_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            run_dir = base / "run"
            self._make_epoch(run_dir, 1)
            snapshot = base / "snapshot"
            receipt = create_snapshot(run_dir, snapshot)
            self.assertEqual(verify_snapshot(snapshot), receipt)
            self.assertEqual(receipt["epoch"], 1)
            self.assertEqual(receipt["run_id"], "e1-test-run")
            output = base / "restored"
            self.assertEqual(restore_snapshot(snapshot, output), receipt)
            for name in CHECKPOINT_FILES:
                self.assertEqual(
                    hashlib.sha256((snapshot / name).read_bytes()).hexdigest(),
                    hashlib.sha256((output / name).read_bytes()).hexdigest(),
                )
            restored = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            self.assertTrue(restored["optimizer_state"]["state"])

    def test_checkpoint_snapshot_rejects_corruption_and_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            run_dir = base / "run"
            self._make_epoch(run_dir, 1)
            snapshot = base / "snapshot"
            create_snapshot(run_dir, snapshot)
            with self.assertRaises(FileExistsError):
                create_snapshot(run_dir, snapshot)
            (snapshot / "last.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Checksum snapshot sai"):
                verify_snapshot(snapshot)

    def test_snapshot_waits_for_epoch_sidecars_written_after_last_pt(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            run_dir = base / "run"
            self._make_epoch(run_dir, 2, best_epoch=1)
            last = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
            complete_history = last["history"]
            (run_dir / "history.json").write_text(
                json.dumps(complete_history[:1]), encoding="utf-8"
            )
            snapshot = base / "snapshot"
            sleeps = []

            def finish_runner_sidecars(delay):
                sleeps.append(delay)
                (run_dir / "history.json").write_text(
                    json.dumps(complete_history), encoding="utf-8"
                )

            receipt = create_snapshot_when_ready(
                run_dir,
                snapshot,
                attempts=3,
                retry_delay_seconds=0.1,
                sleep_fn=finish_runner_sidecars,
            )
            self.assertEqual(receipt["epoch"], 2)
            self.assertEqual(len(sleeps), 1)
            self.assertEqual(verify_snapshot(snapshot), receipt)

    def test_source_bundle_hashes_and_safe_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            payload = b"print('safe')\n"
            manifest = {
                "base_commit": BASE_COMMIT,
                "files": {"src/example.py": hashlib.sha256(payload).hexdigest()},
            }
            archive_path = base / "bundle.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("src/example.py", payload)
                archive.writestr("source_manifest.json", json.dumps(manifest, sort_keys=True))
            pin = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            extracted = base / "extracted"
            self.assertEqual(
                verify_source_bundle(archive_path, expected_sha256=pin, expected_base_commit=BASE_COMMIT, destination=extracted),
                manifest,
            )
            self.assertEqual((extracted / "src" / "example.py").read_bytes(), payload)

            unsafe = base / "unsafe.zip"
            with zipfile.ZipFile(unsafe, "w") as archive:
                archive.writestr("../escape.py", payload)
                archive.writestr("source_manifest.json", json.dumps({"base_commit": BASE_COMMIT, "files": {"../escape.py": hashlib.sha256(payload).hexdigest()}}))
            with self.assertRaises(ValueError):
                verify_source_bundle(unsafe, expected_sha256=hashlib.sha256(unsafe.read_bytes()).hexdigest(), expected_base_commit=BASE_COMMIT, destination=base / "unsafe-out")
            self.assertFalse((base / "escape.py").exists())

    def test_extracted_source_directory_pin_and_payload_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source"
            source.mkdir()
            payload = b"verified source payload\n"
            (source / "src").mkdir()
            (source / "src" / "module.py").write_bytes(payload)
            manifest = {
                "base_commit": BASE_COMMIT,
                "files": {"src/module.py": hashlib.sha256(payload).hexdigest()},
            }
            manifest_raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            (source / "source_manifest.json").write_bytes(manifest_raw)
            manifest_pin = hashlib.sha256(manifest_raw).hexdigest()
            extracted = base / "copy"
            result = verify_source_directory(
                source,
                expected_manifest_sha256=manifest_pin,
                expected_base_commit=BASE_COMMIT,
                destination=extracted,
            )
            self.assertEqual(result, manifest)
            self.assertEqual((extracted / "src" / "module.py").read_bytes(), payload)

            # Execute the actual bootstrap verifier embedded in the notebook.
            notebook = nbformat.read(NOTEBOOK, as_version=4)
            bootstrap_tree = ast.parse(next(cell.source for cell in notebook.cells if cell.cell_type == 'code' and 'def verify_copy_source_directory' in cell.source))
            function = next(
                node for node in bootstrap_tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "verify_copy_source_directory"
            )
            namespace = {
                "Path": Path,
                "PurePosixPath": __import__("pathlib").PurePosixPath,
                "hashlib": hashlib,
                "json": json,
                "shutil": shutil,
                "sha256_file": lambda value: hashlib.sha256(Path(value).read_bytes()).hexdigest(),
                "SOURCE_MANIFEST_SHA256": manifest_pin,
                "SOURCE_BASE_COMMIT": BASE_COMMIT,
            }
            exec(compile(ast.Module(body=[function], type_ignores=[]), "notebook-source-bootstrap", "exec"), namespace)
            notebook_copy = base / "notebook-copy"
            self.assertEqual(namespace["verify_copy_source_directory"](source, notebook_copy), manifest)
            self.assertEqual((notebook_copy / "src" / "module.py").read_bytes(), payload)

            tampered = base / "tampered"
            shutil.copytree(source, tampered)
            (tampered / "src" / "module.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Source payload hash mismatch"):
                verify_source_directory(
                    tampered,
                    expected_manifest_sha256=manifest_pin,
                    expected_base_commit=BASE_COMMIT,
                    destination=base / "tampered-copy",
                )
            notebook_tampered_copy = base / "notebook-tampered-copy"
            with self.assertRaisesRegex(RuntimeError, "payload SHA mismatch"):
                namespace["verify_copy_source_directory"](tampered, notebook_tampered_copy)
            self.assertFalse(notebook_tampered_copy.exists())
            extra = base / "extra"
            shutil.copytree(source, extra)
            (extra / "unexpected.txt").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "file set"):
                verify_source_directory(
                    extra,
                    expected_manifest_sha256=manifest_pin,
                    expected_base_commit=BASE_COMMIT,
                    destination=base / "extra-copy",
                )
            with self.assertRaisesRegex(RuntimeError, "file set"):
                namespace["verify_copy_source_directory"](extra, base / "notebook-extra-copy")

    def test_e0_validation_loader_uses_directory_or_original_zip_without_repack(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            raw_image = base / "fixture.png"
            from PIL import Image

            Image.new("L", (36, 36), 127).save(raw_image, format="PNG")
            png_bytes = raw_image.read_bytes()
            row = {
                "image_path": "images/validation.png",
                "class_id": 3,
                "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
            }
            e0_dir = base / "e0-directory"
            (e0_dir / "images").mkdir(parents=True)
            (e0_dir / row["image_path"]).write_bytes(png_bytes)
            from_directory = e0_validation_data([row], e0_dir)
            image, class_id = from_directory[0]
            self.assertEqual(tuple(image.shape), (1, 36, 36))
            self.assertEqual(class_id, 3)

            archive_path = base / "e0-original.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.write(raw_image, row["image_path"])
            from_archive = e0_validation_data([row], archive_path)
            archive_image, archive_class = from_archive[0]
            self.assertTrue(torch.equal(image, archive_image))
            self.assertEqual(archive_class, class_id)
            from_directory.close()
            from_archive.close()

    @staticmethod
    def _state(status="ready", private=True):
        return {"metadata": {"info": {"isPrivate": private}}, "status": status}

    @staticmethod
    def _write_probe(folder, receipt):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
        (folder / "checkpoint_receipt.json").write_bytes(raw)
        (folder / "checkpoint_receipt.sha256").write_text(
            json.dumps({"sha256": hashlib.sha256(raw).hexdigest()}), encoding="utf-8"
        )

    def test_private_sink_probe_polls_fresh_latest_and_verifies_nonce_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            statuses = iter(["ready", "pending", "ready", "ready"])
            state_calls = []
            uploads = []
            downloads = []
            uploaded = {}
            stale = {"schema": "e1-kaggle-storage-probe-v1", "run_id": "e1-test-run", "nonce": "0" * 32}

            def state_info(handle):
                self.assertEqual(handle, "owner/e1-checkpoints")
                state_calls.append(handle)
                try:
                    status = next(statuses)
                except StopIteration:
                    status = "ready"
                return self._state(status)

            def upload(handle, folder):
                self.assertEqual(handle, "owner/e1-checkpoints")
                uploads.append(Path(folder).name)
                uploaded.update({p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()})

            def download(handle, output_dir):
                self.assertEqual(handle, "owner/e1-checkpoints")
                target = Path(output_dir)
                self.assertFalse(target.exists(), "every poll must use an unused directory")
                downloads.append(str(target))
                nested = target / "kaggle-returned" / "current"
                receipt = stale if len(downloads) == 1 else json.loads(uploaded["checkpoint_receipt.json"])
                self._write_probe(nested, receipt)
                # The first stale response has its own valid sidecar, but not the new nonce.
                return nested

            sleeps = []
            result = probe_checkpoint_sink(
                handle="owner/e1-checkpoints", run_id="e1-test-run", upload=upload, download=download,
                state_info=state_info, scratch_root=base / "probe", attempts=4, sleep_fn=sleeps.append,
            )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["run_id"], "e1-test-run")
            self.assertEqual(result["readback_attempts"], 3)
            self.assertEqual(len(uploads), 1)
            self.assertEqual(len(downloads), 2)
            self.assertNotEqual(downloads[0], downloads[1])
            self.assertEqual(sleeps, [5, 10])
            self.assertEqual(result["probe_sha256"], hashlib.sha256(uploaded["checkpoint_receipt.json"]).hexdigest())
            self.assertGreaterEqual(len(state_calls), 4)

    def test_checkpoint_snapshot_upload_readback_and_resume_use_latest_verified_content(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            remote = {"status": "ready", "files": {"README.md": b"private sink"}}
            upload_calls = []
            download_paths = []

            def state_info(_handle):
                status = remote["status"]
                if status == "processing":
                    remote["status"] = "ready"
                return self._state(status)

            def upload(_handle, folder):
                upload_calls.append(Path(folder).name)
                remote["status"] = "processing"
                remote["files"] = {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}

            def download(_handle, output_dir):
                target = Path(output_dir)
                self.assertFalse(target.exists())
                download_paths.append(str(target))
                nested = target / "returned" / "snapshot"
                nested.mkdir(parents=True)
                for name, payload in remote["files"].items():
                    (nested / name).write_bytes(payload)
                remote["status"] = "ready"
                return nested

            inspect = inspect_checkpoint_sink_for_new_run(
                handle="owner/sink", run_id="e1-test-run", download=download,
                state_info=state_info, scratch_root=base / "inspect", attempts=3,
            )
            self.assertFalse(inspect["existing_probe"])

            run_dir = base / "run"
            self._make_epoch(run_dir, 1)
            snapshot = base / "snapshot"
            receipt = create_snapshot(run_dir, snapshot)
            round_trip = publish_snapshot_round_trip(
                handle="owner/sink", snapshot_dir=snapshot, expected_receipt=receipt,
                upload=upload, download=download, state_info=state_info,
                scratch_root=base / "publish", attempts=4, sleep_fn=lambda _seconds: None,
            )
            self.assertEqual({key: value for key, value in round_trip.items() if key in receipt}, receipt)
            self.assertEqual(round_trip["readback_attempts"], 2)
            self.assertEqual(len(upload_calls), 1)

            restored_snapshot = base / "restored-snapshot"
            resume = download_latest_snapshot(
                handle="owner/sink", download=download, state_info=state_info,
                destination=restored_snapshot, scratch_root=base / "resume-readback", attempts=3,
            )
            self.assertEqual({key: value for key, value in resume.items() if key in receipt}, receipt)
            restored = base / "restored-run"
            restore_snapshot(restored_snapshot, restored)
            for name in CHECKPOINT_FILES:
                self.assertEqual((restored / name).read_bytes(), (run_dir / name).read_bytes())
            restored_last = torch.load(restored / "last.pt", map_location="cpu", weights_only=True)
            self.assertTrue(restored_last["optimizer_state"]["state"])
            self.assertEqual(len(upload_calls), 1)
            self.assertEqual(len(download_paths), 3)

    def test_sink_refuses_non_private_unknown_status_and_existing_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            with self.assertRaisesRegex(ValueError, "not verified Private"):
                inspect_checkpoint_sink_for_new_run(
                    handle="owner/sink", run_id="run", download=lambda *_: None,
                    state_info=lambda _h: self._state(private=False), scratch_root=base / "not-private", attempts=1,
                )
            with self.assertRaisesRegex(ValueError, "unknown or failed status"):
                inspect_checkpoint_sink_for_new_run(
                    handle="owner/sink", run_id="run", download=lambda *_: None,
                    state_info=lambda _h: self._state("error"), scratch_root=base / "failed-status", attempts=1,
                )

            def training_download(_handle, output_dir):
                target = Path(output_dir); target.mkdir(parents=True)
                (target / "best.pt").write_bytes(b"protected checkpoint")
                return target
            with self.assertRaisesRegex(ValueError, "choose resume"):
                inspect_checkpoint_sink_for_new_run(
                    handle="owner/sink", run_id="run", download=training_download,
                    state_info=lambda _h: self._state(), scratch_root=base / "training-present", attempts=1,
                )

    def test_partial_probe_is_recoverable_and_retry_does_not_overwrite_remote_content(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            partial = {"checkpoint_receipt.json": json.dumps({
                "schema": "e1-kaggle-storage-probe-v1", "run_id": "same-run", "nonce": "a" * 32
            }).encode("utf-8")}
            remote = {"files": dict(partial)}
            previous = dict(partial)

            def download(_handle, output_dir):
                target = Path(output_dir); target.mkdir(parents=True)
                for name, value in remote["files"].items(): (target / name).write_bytes(value)
                return target

            inspect = inspect_checkpoint_sink_for_new_run(
                handle="owner/sink", run_id="same-run", download=download,
                state_info=lambda _h: self._state(), scratch_root=base / "inspect", attempts=1,
            )
            self.assertTrue(inspect["recoverable_partial_probe"])

            def upload(_handle, folder):
                remote["files"] = {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}

            result = probe_checkpoint_sink(
                handle="owner/sink", run_id="same-run", upload=upload, download=download,
                state_info=lambda _h: self._state(), scratch_root=base / "retry", attempts=2,
                sleep_fn=lambda _seconds: None,
            )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(previous, partial)
            self.assertEqual(set(remote["files"]), {"checkpoint_receipt.json", "checkpoint_receipt.sha256"})

    def test_stale_latest_checkpoint_never_passes_and_upload_is_not_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); uploads=[]; downloads=[]
            stale = {"README.md": b"old latest"}
            def upload(_handle, _folder): uploads.append(1)
            def download(_handle, output_dir):
                target=Path(output_dir); target.mkdir(parents=True); downloads.append(target)
                (target/"README.md").write_bytes(stale["README.md"]); return target
            with self.assertRaisesRegex(RuntimeError, "after 2 polls"):
                probe_checkpoint_sink(
                    handle="owner/sink", run_id="run", upload=upload, download=download,
                    state_info=lambda _h: self._state(), scratch_root=base/"stale", attempts=2,
                    sleep_fn=lambda _seconds: None,
                )
            self.assertEqual(len(uploads), 1)
            self.assertEqual(len(downloads), 2)
            self.assertNotEqual(downloads[0], downloads[1])


if __name__ == "__main__":
    unittest.main()

"""End-to-end fixture tests for the E2-A private checkpoint preflight."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import torch

from experiments.e1.kaggle_training import create_snapshot, publish_snapshot_round_trip, verify_snapshot
from experiments.e2a.checkpoint_orchestration import (
    kaggle_sink_state_info,
    classify_kaggle_error,
    preflight_checkpoint_sink,
    require_matching_preflight,
    safe_exception_summary,
    training_output_path,
    verify_checkpoint_sink_init_metadata,
    verify_kaggle_api_contract,
)
from overlap_digits.training.checkpoint import create_checkpoint, save_epoch_checkpoints


HANDLE = "phngngbchminh/e2a-capsnet-checkpoints"
RUN_ID = "e2a-checkpoint-fixture"
MANIFEST = "a" * 64
CONFIG = "b" * 64
SOURCE = "c" * 64


def _checkpoint_run(root: Path) -> tuple[Path, dict]:
    output = root / "trainer-output"
    output.mkdir()
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones((1, 2))).sum().backward()
    optimizer.step()
    checkpoint = create_checkpoint(
        model=model, optimizer=optimizer, epoch=1, seed=42,
        best_val_all_label_accuracy=0.5, run_id=RUN_ID,
        code_commit="74b8c224cbfb15197ee2cd04374e31bd4368a51a",
        config={"experiment": "E2-A", "lr": 0.001}, preprocessing={"mode": "locked"},
        input_size=[1, 36, 36], dataset_version="E2-A-fixture", manifest_hash=MANIFEST,
        class_mapping_version="74b8c224cbfb15197ee2cd04374e31bd4368a51a",
    )
    checkpoint.update(
        best_epoch=1,
        history=[{"epoch": 1, "train": {"loss": 0.5},
                  "validation": {"all_label_accuracy": 0.5}, "is_best": True}],
        e1_state={"config_hash": CONFIG, "source_tree_sha256": SOURCE,
                  "scheduler": None, "bad_epochs": 0},
    )
    save_epoch_checkpoints(checkpoint, output, is_best=True)
    (output / "history.json").write_text(json.dumps(checkpoint["history"]), encoding="utf-8")
    (output / "benchmark.json").write_text(json.dumps({"fixture": True}), encoding="utf-8")
    (output / "best_validation.json").write_text(json.dumps({"epoch": 1}), encoding="utf-8")
    return output, checkpoint


class FakeKaggleApi:
    """Imitates Kaggle API 2.0.2 path/force/unzip call shape and version delay."""

    def __init__(self):
        self.remote = {
            "README.md": b"initial private sink",
            "dataset-metadata.json": json.dumps({"id": HANDLE, "isPrivate": True}).encode(),
        }
        self.uploads = 0
        self.version = 0
        self.pending = 0
        self.download_paths = []

    def authenticate(self):
        return None

    def dataset_metadata(self, dataset, path):
        output = Path(path) / "dataset-metadata.json"
        output.write_bytes(self.remote["dataset-metadata.json"])
        return str(output)

    def dataset_status(self, dataset):
        if self.pending:
            self.pending -= 1
            return "PROCESSING"
        return "READY"

    def dataset_download_files(self, dataset, path=None, force=False, quiet=True, unzip=False, licenses=None):
        self.download_paths.append((dataset, path, force, quiet, unzip))
        if not force or not quiet or unzip:
            raise AssertionError("fresh download must force and be quiet, but not auto-extract")
        target = Path(path)
        payload = target / "remote-download.zip"
        with zipfile.ZipFile(payload, "w") as archive:
            for name, content in self.remote.items():
                archive.writestr(name, content)
        return None

    def upload(self, handle, folder):
        if handle != HANDLE:
            raise AssertionError("wrong sink")
        self.uploads += 1
        self.version += 1
        self.remote = {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}
        self.pending = 1


class E2ACheckpointOrchestrationTests(unittest.TestCase):
    def test_bootstrap_contract_and_output_collision_policy(self):
        root = Path(__file__).parents[1]
        metadata = root / "experiments/e2a/checkpoint_sink_init/E2-A/dataset-metadata.json"
        self.assertEqual(verify_checkpoint_sink_init_metadata(metadata, HANDLE)["id"], HANDLE)
        api = FakeKaggleApi()
        contract = verify_kaggle_api_contract(api)
        self.assertIn("force", contract["dataset_download_files"])
        bad = {"id": HANDLE, "title": "bad", "licenses": []}
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "metadata.json"
            invalid.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_checkpoint_sink_init_metadata(invalid, HANDLE)
            output = training_output_path(Path(tmp) / "runs", "new", RUN_ID)
            output.parent.mkdir()
            output.mkdir()
            with self.assertRaises(FileExistsError):
                training_output_path(output.parent, "new", RUN_ID)
            resumed = training_output_path(output.parent, "resume", RUN_ID, nonce="12345678")
            self.assertNotEqual(resumed, output)
            self.assertFalse(resumed.exists())
            (output.parent / f"{RUN_ID}--resume-12345678").mkdir()
            with self.assertRaises(FileExistsError):
                training_output_path(output.parent, "resume", RUN_ID, nonce="12345678")

    def test_complete_new_probe_publish_fresh_readback_resume_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api = FakeKaggleApi()
            download = lambda handle, folder: __import__(
                "experiments.e2a.train", fromlist=["fresh_kaggle_api_download"]
            ).fresh_kaggle_api_download(api, handle, folder)
            state = lambda handle: {"metadata": {"isPrivate": True}, "status": api.dataset_status(handle)}
            scratch = root / "metadata-read"
            info = kaggle_sink_state_info(api, HANDLE, scratch)
            self.assertEqual(info["status"], "READY")
            self.assertFalse(scratch.exists())

            new = preflight_checkpoint_sink(
                handle=HANDLE, mode="new", run_id=RUN_ID, manifest_sha256=MANIFEST,
                config_sha256=CONFIG, source_sha256=SOURCE, upload=api.upload,
                download=download, state_info=state, scratch_root=root / "new-preflight",
                attempts=3, sleep_fn=lambda _s: None,
            )
            require_matching_preflight(new, mode="new", handle=HANDLE, run_id=RUN_ID,
                                        manifest_sha256=MANIFEST, config_sha256=CONFIG,
                                        source_sha256=SOURCE)
            self.assertEqual(new["storage_probe"]["status"], "PASS")
            self.assertEqual(api.uploads, 1)
            self.assertTrue(all(Path(call[1]).is_absolute() for call in api.download_paths))
            self.assertEqual(len({call[1] for call in api.download_paths}), len(api.download_paths))

            run_dir, _ = _checkpoint_run(root)
            snapshot = root / "snapshot-epoch-1"
            receipt = create_snapshot(run_dir, snapshot)
            published = publish_snapshot_round_trip(
                handle=HANDLE, snapshot_dir=snapshot, expected_receipt=receipt,
                upload=api.upload, download=download, state_info=state,
                scratch_root=root / "publish", attempts=4, sleep_fn=lambda _s: None,
            )
            self.assertEqual(published["epoch"], 1)
            self.assertEqual(verify_snapshot(snapshot), receipt)

            resume = preflight_checkpoint_sink(
                handle=HANDLE, mode="resume", run_id=RUN_ID,
                manifest_sha256=MANIFEST, config_sha256=CONFIG, source_sha256=SOURCE,
                upload=api.upload, download=download, state_info=state,
                scratch_root=root / "resume-preflight", attempts=4, sleep_fn=lambda _s: None,
            )
            require_matching_preflight(resume, mode="resume", handle=HANDLE, run_id=RUN_ID,
                                        manifest_sha256=MANIFEST, config_sha256=CONFIG,
                                        source_sha256=SOURCE)
            self.assertFalse(resume["upload_performed"])
            self.assertEqual(resume["resume_epoch"], 1)
            resume_snapshot = root / "resumed-snapshot"
            from experiments.e1.kaggle_training import download_latest_snapshot, restore_snapshot
            download_latest_snapshot(handle=HANDLE, download=download, state_info=state,
                                     destination=resume_snapshot, scratch_root=root / "resume-read",
                                     attempts=4, sleep_fn=lambda _s: None)
            restored = training_output_path(root / "runs", "resume", RUN_ID, nonce="abcdefgh")
            restore_snapshot(resume_snapshot, restored)
            self.assertEqual((restored / "last.pt").read_bytes(), (run_dir / "last.pt").read_bytes())
            self.assertEqual(api.uploads, 2)

    def test_fresh_readback_rejects_stale_or_corrupt_remote_and_does_not_reupload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api = FakeKaggleApi()
            api.remote = {"checkpoint_receipt.json": b"stale"}
            download = lambda handle, folder: __import__(
                "experiments.e2a.train", fromlist=["fresh_kaggle_api_download"]
            ).fresh_kaggle_api_download(api, handle, folder)
            state = lambda handle: {"metadata": {"isPrivate": True}, "status": "READY"}
            before = api.uploads
            with self.assertRaises(RuntimeError):
                preflight_checkpoint_sink(
                    handle=HANDLE, mode="resume", run_id=RUN_ID, manifest_sha256=MANIFEST,
                    config_sha256=CONFIG, source_sha256=SOURCE, upload=api.upload,
                    download=download, state_info=state, scratch_root=root / "bad-resume",
                    attempts=2, sleep_fn=lambda _s: None,
                )
            self.assertEqual(api.uploads, before)

            exc = RuntimeError("Authorization: Bearer secret-token KAGGLE_KEY=super-secret")
            rendered = json.dumps(safe_exception_summary(exc))
            self.assertNotIn("secret-token", rendered)
            self.assertNotIn("super-secret", rendered)

    def test_kaggle_failure_categories_are_distinguished(self):
        class HttpError(Exception):
            def __init__(self, code):
                self.response = type("Response", (), {"status_code": code})()
        self.assertEqual(classify_kaggle_error(HttpError(403)), "AUTH_OR_PRIVATE_PERMISSION")
        self.assertEqual(classify_kaggle_error(HttpError(404)), "DATASET_NOT_FOUND")
        self.assertEqual(classify_kaggle_error(HttpError(429)), "RATE_LIMIT")
        self.assertEqual(classify_kaggle_error(TimeoutError("timed out")), "NETWORK")
        self.assertEqual(classify_kaggle_error(ValueError("SHA-256 mismatch")), "INTEGRITY")


if __name__ == "__main__":
    unittest.main()
